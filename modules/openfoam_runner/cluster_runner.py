"""
cluster_runner.py — SSH/SCP-based SLURM job submission for OpenFOAM on HPC clusters.

Handles:
  - Uploading OpenFOAM case directories to the cluster via scp
  - Generating SLURM batch scripts (mesh, solve, reconstruct)
  - Submitting jobs via ssh + sbatch
  - Polling job status via squeue/sacct
  - Downloading results back to the local machine

Usage is transparent to the rest of the pipeline: OpenFOAMRunner delegates
to ClusterRunner when execution_mode == "cluster".
"""

import os
import re
import time
import logging
import subprocess
import shutil
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List
import paramiko

logger = logging.getLogger(__name__)

# Used only when snappyHexMesh runs without -overwrite: rebuild the final stage mesh on the master
# case and promote it to constant/polyMesh so later steps (checkMesh, download) are unchanged.
PROMOTE_FINAL_MESH_SCRIPT = """#!/bin/bash
set -e
LATEST=$(cd processor0 && ls -d [0-9]* | sort -g | tail -1)
if [ ! -d "processor0/$LATEST/polyMesh" ]; then
    echo "ERROR: processor0/$LATEST/polyMesh not found; snappyHexMesh wrote no stage mesh."
    exit 1
fi
# Final per-processor mesh next to the final fields (nSurfaceLayers, thickness, ...)
for p in processor*; do
    rm -rf "$p/constant/polyMesh"
    cp -r "$p/$LATEST/polyMesh" "$p/constant/polyMesh"
done
reconstructPar -latestTime 2>&1 | tee log.reconstructParMesh
if [ ! -d "$LATEST/polyMesh" ]; then
    echo "ERROR: reconstructPar did not write $LATEST/polyMesh."
    exit 1
fi
rm -rf constant/polyMesh
cp -r "$LATEST/polyMesh" constant/polyMesh
echo "$LATEST" > final_mesh_time
echo "Promoted time $LATEST/polyMesh to constant/polyMesh"
"""

MESH_QUALITY_DIAGNOSTICS_SCRIPT = """#!/bin/bash
set +e

write_quality_dict() {
    cat > system/meshQualityDict <<EOF
FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    location "system";
    object meshQualityDict;
}

maxNonOrtho $1;
maxBoundarySkewness $2;
maxInternalSkewness $3;
maxConcave 180;
minVol -1e30;
minTetQuality -1e30;
minArea -1e30;
minTwist -1e30;
minDeterminant -1e30;
minFaceWeight -1e30;
minVolRatio -1e30;
minTriangleTwist -1e30;
EOF
}

run_quality_check() {
    label="$1"
    log="log.meshQuality.$label"
    checkMesh -allGeometry -constant -meshQuality > "$log" 2>&1
    checkmesh_rc=$?
    count=$(sed -nE 's/.*Writing ([0-9]+) faces in error to set meshQualityFaces.*/\\1/p' "$log" | tail -1)
    if [ -z "$count" ]; then
        if grep -q 'Mesh OK\\.' "$log"; then
            count=0
        else
            count=NA
        fi
    fi
    echo "${label}_exit_code=$checkmesh_rc" >> log.meshQualityCounts
    echo "$label=$count" >> log.meshQualityCounts
}

: > log.meshQualityCounts
write_quality_dict 90 1e30 1e30
{
    echo "checkMesh meshQualityDict: system/meshQualityDict"
    cat system/meshQualityDict
} > log.meshQualityDict
checkMesh -allGeometry -constant -meshQuality > log.checkMesh 2>&1
checkmesh_rc=$?
echo "checkMesh_exit_code=$checkmesh_rc" >> log.meshQualityCounts

if checkMesh -help 2>&1 | grep -q -- '-writeFields'; then
    checkMesh -allGeometry -constant -writeFields '(nonOrthoAngle skewness)' \\
        > log.checkMeshFields 2>&1
else
    echo "This checkMesh build does not support -writeFields; using meshQualityDict threshold face sets." \\
        > log.checkMeshFields
fi

for threshold in 60 65 70 80; do
    write_quality_dict "$threshold" 1e30 1e30
    run_quality_check "non_ortho_faces_gt_$threshold"
done
write_quality_dict 180 4 4
run_quality_check "skewness_faces_gt_4"

write_quality_dict 90 1e30 1e30
exit 0
"""


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ClusterConfig:
    """All settings needed to talk to the HPC cluster."""
    hostname: str = "hpc-core.um.si"
    username: str = "adum"
    remote_base_dir: str = "/home/adum/openfoam_test"

    # Singularity container (set to None for native OpenFOAM installs)
    container_path: Optional[str] ="/home/adum/containers/ofv11s.sif"

    # OpenFOAM sourcing command (used when container_path is None)
    # This gets run at the top of every SLURM script to set up the OF env.
    of_source_cmd: str = (
        "source /opt/OpenFOAM/OpenFOAM-11/etc/bashrc 2>/dev/null || "
        "source /opt/openfoam11/etc/bashrc 2>/dev/null || "
        "source /usr/lib/openfoam/openfoam11/etc/bashrc 2>/dev/null || "
        "echo 'WARNING: OpenFOAM bashrc not found'"
    )

    # Solver command for the cluster (simpleFoam for v2012, foamRun for v11)
    solver_cmd: str = "foamRun"

    # SLURM resource defaults
    n_cores: int = 16
    mem_per_cpu: str = "5G"
    max_wall_time_mesh: str = "12:00:00"
    max_wall_time_solve: str = "6:00:00"    # FIXED: was 6-00:00:00 (6 days); 16 cores ~20-30min/AoA, 6h is safe margin
    max_wall_time_reconstruct: str = "01:00:00"
    node_list: Optional[str] = "hpc-core-15"           # Single node — SLURM queues here until free. Change to hpc-core-16/17 if needed.

    # SLURM modules to load
    # Note: singularity/3.7.1 is required for containerized OpenFOAM.
    modules: List[str] = field(default_factory=lambda: ["gnu9/9.4.0", "openmpi4/4.1.1", "singularity/3.7.1"])

    # Polling
    poll_interval_seconds: int = 30
    max_poll_time_seconds: int = 7 * 24 * 3600  # 7 days absolute max

    # SSH options  (StrictHostKeyChecking=no avoids interactive prompts on first connect)
    ssh_opts: str = "-o StrictHostKeyChecking=no -o ConnectTimeout=10 -o BatchMode=yes"
    ssh_key_path: Optional[str] = None
    ssh_password: Optional[str] = None  # Alternative to key-based auth

    def __post_init__(self):
        if self.ssh_key_path:
            normalized = Path(self.ssh_key_path).expanduser()
            self.ssh_key_path = str(normalized) if normalized.is_absolute() else str(normalized.absolute())

    @property
    def ssh_identity(self) -> str:
        if self.ssh_key_path:
            return f'-i "{self.ssh_key_path}"'
        return ""

    @property
    def ssh_target(self) -> str:
        return f"{self.username}@{self.hostname}"


# ─────────────────────────────────────────────────────────────────────────────
# Cluster Runner
# ─────────────────────────────────────────────────────────────────────────────

class ClusterRunner:
    """Manages the lifecycle of an OpenFOAM case on a remote SLURM cluster."""

    def __init__(self, config: ClusterConfig):
        self.cfg = config
        self._ssh_client = None

    def _get_ssh_client(self):
        """Get or create a Paramiko SSH client with authentication."""
        if self._ssh_client and self._ssh_client.get_transport() and self._ssh_client.get_transport().is_active():
            return self._ssh_client

        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

        try:
            if self.cfg.ssh_key_path:
                # Key-based auth
                private_key = paramiko.RSAKey.from_private_key_file(self.cfg.ssh_key_path)
                client.connect(
                    hostname=self.cfg.hostname,
                    username=self.cfg.username,
                    pkey=private_key,
                    timeout=10
                )
            elif self.cfg.ssh_password:
                # Password auth
                client.connect(
                    hostname=self.cfg.hostname,
                    username=self.cfg.username,
                    password=self.cfg.ssh_password,
                    timeout=10
                )
            else:
                raise ValueError("Either ssh_key_path or ssh_password must be provided for cluster authentication")

            self._ssh_client = client
            return client
        except Exception as e:
            logger.error(f"SSH connection failed: {e}")
            raise

    # ── SSH / SCP helpers ────────────────────────────────────────────────

    def _run_local(self, cmd: str, timeout: int = 300) -> subprocess.CompletedProcess:
        """Run a command locally (PowerShell-safe) and return CompletedProcess."""
        logger.debug(f"LOCAL CMD: {cmd}")
        try:
            result = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, timeout=timeout
            )
            if result.returncode != 0:
                logger.warning(f"Command exited {result.returncode}: {cmd}\nSTDERR: {result.stderr[:500]}")
            return result
        except subprocess.TimeoutExpired:
            logger.error(f"Command timed out after {timeout}s: {cmd}")
            raise

    def run_remote(self, cmd: str, timeout: int = 60):
        """Execute a command on the cluster via SSH using Paramiko."""
        client = self._get_ssh_client()
        try:
            stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
            # Read output
            stdout_data = stdout.read().decode('utf-8')
            stderr_data = stderr.read().decode('utf-8')
            returncode = stdout.channel.recv_exit_status()

            # Create a subprocess.CompletedProcess-like object for compatibility
            class CompletedProcess:
                def __init__(self, returncode, stdout, stderr):
                    self.returncode = returncode
                    self.stdout = stdout
                    self.stderr = stderr

            return CompletedProcess(returncode, stdout_data, stderr_data)
        except Exception as e:
            logger.error(f"SSH command failed: {e}")
            raise

    def check_connectivity(self) -> bool:
        """Quick SSH connectivity test."""
        if self.cfg.ssh_key_path and not Path(self.cfg.ssh_key_path).exists():
            logger.error(
                f"SSH key file does not exist: {self.cfg.ssh_key_path}. "
                "Please verify the path passed to ClusterConfig.ssh_key_path."
            )
            return False
        if not self.cfg.ssh_key_path and not self.cfg.ssh_password:
            logger.error("Neither SSH key path nor password provided for cluster authentication.")
            return False
        try:
            res = self.run_remote("echo OK", timeout=15)
            ok = res.returncode == 0 and "OK" in res.stdout
            if ok:
                logger.info(f"SSH to {self.cfg.ssh_target} — OK")
            else:
                logger.error(f"SSH to {self.cfg.ssh_target} failed: {res.stderr}")
            return ok
        except Exception as e:
            logger.error(f"SSH connectivity check failed: {e}")
            return False

    def get_node_status(self) -> list:
        """
        Queries SLURM sinfo for compute nodes and returns a list of node status dicts.
        Each dict contains: node, partition, state, cpus (alloc/idle/other/total), memory_mb.
        """
        nodes = []
        try:
            res = self.run_remote('sinfo -N -o "%N|%P|%C|%T|%m" -h', timeout=15)
            if res.returncode == 0 and res.stdout.strip():
                for line in res.stdout.strip().split("\n"):
                    parts = [p.strip() for p in line.split("|")]
                    if len(parts) >= 4:
                        node_name = parts[0]
                        partition = parts[1]
                        cpus = parts[2]  # format A/I/O/T e.g. 16/48/0/64
                        state = parts[3]
                        mem = parts[4] if len(parts) > 4 else ""
                        
                        # Parse CPU numbers if possible
                        idle_cpus = "?"
                        total_cpus = "?"
                        cpu_parts = cpus.split("/")
                        if len(cpu_parts) == 4:
                            idle_cpus = cpu_parts[1]
                            total_cpus = cpu_parts[3]

                        nodes.append({
                            "node": node_name,
                            "partition": partition,
                            "state": state,
                            "cpus": cpus,
                            "idle_cpus": idle_cpus,
                            "total_cpus": total_cpus,
                            "memory": mem,
                        })
        except Exception as e:
            logger.error(f"Failed to query node status: {e}")
        return nodes


    # ── File Transfer ────────────────────────────────────────────────────

    DEFAULT_UPLOAD_EXCLUDES = (
        "constant/polyMesh",
        "processor*",
        "postProcessing",
        "log.*",
        "log_*",
        "*.log",
        "__pycache__",
        ".git",
    )

    def upload_case(self, local_dir: str, remote_dir: str, exclude_patterns=None) -> bool:
        """Upload a local case directory to the cluster using Paramiko SFTP.
        
        Excludes constant/polyMesh, processor*, postProcessing, and log files by default.
        """
        client = self._get_ssh_client()
        excludes = exclude_patterns if exclude_patterns is not None else self.DEFAULT_UPLOAD_EXCLUDES
        try:
            t0 = time.time()
            # Ensure remote parent dir exists
            remote_parent = os.path.dirname(remote_dir.rstrip('/'))
            self.run_remote(f"mkdir -p {remote_parent}")

            sftp = client.open_sftp()
            logger.info(f"Uploading {local_dir} → {self.cfg.ssh_target}:{remote_dir}")

            total_bytes = self._upload_dir_sftp(sftp, local_dir, remote_dir, local_root=local_dir, excludes=excludes)

            sftp.close()
            duration = max(time.time() - t0, 0.001)
            size_mb = total_bytes / (1024 * 1024)
            self.last_upload_time = duration
            self.last_upload_bytes = total_bytes
            logger.info(f"Upload complete: {size_mb:.2f} MB in {duration:.2f} s ({size_mb / duration:.2f} MB/s)")
            return True
        except Exception as e:
            logger.error(f"Upload failed: {e}")
            return False

    def _should_exclude(self, rel_path: str, filename: str, excludes: tuple) -> bool:
        norm_rel = rel_path.replace("\\", "/").strip("/")
        if "constant/polyMesh" in excludes:
            if norm_rel == "constant/polyMesh" or norm_rel.startswith("constant/polyMesh/"):
                return True
            if filename == "polyMesh" and "constant" in norm_rel:
                return True
        if "processor*" in excludes and filename.startswith("processor"):
            return True
        if "postProcessing" in excludes:
            if norm_rel == "postProcessing" or norm_rel.startswith("postProcessing/"):
                return True
        if "log.*" in excludes and filename.startswith("log."):
            return True
        if "log_*" in excludes and filename.startswith("log_"):
            return True
        if "*.log" in excludes and filename.endswith(".log"):
            return True
        if filename in ("__pycache__", ".git"):
            return True
        return False

    def _upload_dir_sftp(self, sftp, local_path, remote_path, local_root=None, excludes=None) -> int:
        """Recursively upload a directory via SFTP with exclusions, returning total bytes uploaded."""
        total_bytes = 0
        local_root = local_root or local_path
        excludes = excludes or self.DEFAULT_UPLOAD_EXCLUDES
        rel_path = os.path.relpath(local_path, local_root)
        filename = os.path.basename(local_path)

        if rel_path != "." and self._should_exclude(rel_path, filename, excludes):
            logger.debug(f"SFTP upload skipped excluded item: {rel_path}")
            return 0

        if os.path.isfile(local_path):
            file_size = os.path.getsize(local_path)
            sftp.put(local_path, remote_path)
            return file_size
        else:
            try:
                sftp.mkdir(remote_path)
            except IOError:
                pass  # Directory might already exist
            for item in os.listdir(local_path):
                local_item = os.path.join(local_path, item)
                item_rel = os.path.relpath(local_item, local_root)
                if self._should_exclude(item_rel, item, excludes):
                    logger.debug(f"SFTP upload skipped excluded item: {item_rel}")
                    continue
                remote_item = f"{remote_path}/{item}"
                total_bytes += self._upload_dir_sftp(sftp, local_item, remote_item, local_root, excludes)
        return total_bytes

    def download_dir(self, remote_path: str, local_path: str) -> bool:
        """Download a remote directory/file to local using Paramiko SFTP."""
        client = self._get_ssh_client()
        try:
            t0 = time.time()
            sftp = client.open_sftp()
            logger.info(f"Downloading {self.cfg.ssh_target}:{remote_path} → {local_path}")

            total_bytes = self._download_dir_sftp(sftp, remote_path, local_path)

            sftp.close()
            duration = max(time.time() - t0, 0.001)
            size_mb = total_bytes / (1024 * 1024)
            self.last_download_time = duration
            self.last_download_bytes = total_bytes
            logger.info(f"Download complete: {size_mb:.2f} MB in {duration:.2f} s ({size_mb / duration:.2f} MB/s)")
            return True
        except Exception as e:
            logger.error(f"Download failed: {e}")
            return False

    def _download_dir_sftp(self, sftp, remote_path, local_path) -> int:
        """Recursively download a directory via SFTP, returning total bytes downloaded."""
        logger.debug(f"SFTP download: {remote_path} -> {local_path}")
        total_bytes = 0
        try:
            # Try to list the directory - if this succeeds, it's a directory
            items = sftp.listdir(remote_path)
            logger.debug(f"Directory {remote_path} contains: {items}")
            os.makedirs(local_path, exist_ok=True)
            for item in items:
                remote_item = f"{remote_path}/{item}"
                local_item = os.path.join(local_path, item)
                total_bytes += self._download_dir_sftp(sftp, remote_item, local_item)
        except IOError as e:
            # listdir failed, so it's probably a file
            logger.debug(f"Treating {remote_path} as file (listdir failed: {e})")
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            try:
                attrs = sftp.stat(remote_path)
                file_size = getattr(attrs, 'st_size', 0)
            except Exception:
                file_size = 0
            sftp.get(remote_path, local_path)
            total_bytes += file_size
        return total_bytes

    def clean_remote_dir(self, remote_dir: str) -> bool:
        """Clean contents of remote directory (e.g. before retry)."""
        res = self.run_remote(f"rm -rf {remote_dir}/*")
        return res.returncode == 0

    def download_poly_mesh(self, remote_base_dir: str, local_base_dir: str) -> bool:
        """Download constant/polyMesh from cluster."""
        remote_poly = f"{remote_base_dir}/constant/polyMesh"
        local_poly = os.path.join(local_base_dir, "constant", "polyMesh")
        if os.path.exists(local_poly):
            import shutil
            shutil.rmtree(local_poly, ignore_errors=True)
        os.makedirs(local_poly, exist_ok=True)
        return self.download_dir(remote_poly, local_poly)

    # ── SLURM Job Management ─────────────────────────────────────────────

    def submit_job(
        self,
        remote_dir: str,
        slurm_script: str,
        dependency: str | None = None,
    ) -> Optional[str]:
        """Submit a SLURM job and return the job ID, or None on failure."""
        dependency_arg = f" --dependency=afterok:{dependency}" if dependency else ""
        cmd = (
            f"cd {shlex.quote(remote_dir)} && sbatch{dependency_arg} "
            f"{shlex.quote(slurm_script)}"
        )
        res = self.run_remote(cmd, timeout=30)
        if res.returncode != 0:
            logger.error(f"sbatch failed: {res.stderr}")
            return None
        # Parse "Submitted batch job 123456"
        match = re.search(r"Submitted batch job (\d+)", res.stdout)
        if match:
            job_id = match.group(1)
            logger.info(f"Submitted SLURM job {job_id} ({slurm_script} in {remote_dir})")
            return job_id
        logger.error(f"Could not parse job ID from sbatch output: {res.stdout}")
        return None

    def check_job_status(self, job_id: str) -> str:
        """
        Returns one of: PENDING, RUNNING, COMPLETED, FAILED, CANCELLED, TIMEOUT, UNKNOWN.
        """
        # First try squeue (for running/pending jobs)
        res = self.run_remote(f"squeue -j {job_id} -h -o '%T'", timeout=15)
        if res.returncode == 0 and res.stdout.strip():
            state = res.stdout.strip().split('\n')[0].strip()
            if state in ("PENDING", "RUNNING", "COMPLETING"):
                return state

        # Job not in squeue → check sacct for final state
        res = self.run_remote(
            f"sacct -j {job_id} --format=State --noheader -P", timeout=15
        )
        if res.returncode == 0 and res.stdout.strip():
            # sacct may return multiple lines (job + job.batch); take the first
            states = [s.strip() for s in res.stdout.strip().split('\n') if s.strip()]
            if states:
                state = states[0]
                if "COMPLETED" in state:
                    return "COMPLETED"
                elif "FAILED" in state:
                    return "FAILED"
                elif "CANCELLED" in state:
                    return "CANCELLED"
                elif "TIMEOUT" in state:
                    return "TIMEOUT"
                return state
        return "UNKNOWN"

    def wait_for_job(self, job_id: str, phase_name: str = "job") -> bool:
        """
        Polls until the job finishes. Returns True if COMPLETED, False otherwise.
        """
        logger.info(f"Waiting for SLURM job {job_id} ({phase_name})...")
        start = time.time()
        last_log = 0

        while True:
            elapsed = time.time() - start
            if elapsed > self.cfg.max_poll_time_seconds:
                logger.error(f"Job {job_id} exceeded max poll time ({self.cfg.max_poll_time_seconds}s). Giving up.")
                return False

            status = self.check_job_status(job_id)

            # Log every 5 minutes or on state change
            if elapsed - last_log > 300:
                logger.info(f"  [{phase_name}] Job {job_id}: {status}  (elapsed {elapsed/60:.0f} min)")
                last_log = elapsed

            if status == "COMPLETED":
                logger.info(f"Job {job_id} ({phase_name}) COMPLETED after {elapsed/60:.1f} min")
                return True
            elif status in ("FAILED", "CANCELLED", "TIMEOUT"):
                logger.error(f"Job {job_id} ({phase_name}) ended with status: {status}")
                return False
            elif status == "UNKNOWN":
                # Could be a transient issue; retry a few times
                logger.warning(f"Job {job_id} status UNKNOWN — retrying in {self.cfg.poll_interval_seconds}s")

            time.sleep(self.cfg.poll_interval_seconds)

    # ── SLURM Script Generation ──────────────────────────────────────────

    def _slurm_header(self, job_name: str, n_tasks: int, wall_time: str,
                      mem_per_cpu: str, log_prefix: str) -> str:
        """Build the #SBATCH header block."""
        lines = [
            "#!/bin/bash",
            f"#SBATCH --job-name={job_name}",
            f"#SBATCH --output={log_prefix}.out",
            f"#SBATCH --error={log_prefix}.err",
            "#SBATCH --nodes=1",
            f"#SBATCH --ntasks-per-node={n_tasks}",
            f"#SBATCH --time={wall_time}",
            f"#SBATCH --mem-per-cpu={mem_per_cpu}",
        ]
        if self.cfg.node_list:
            lines.append(f"#SBATCH --nodelist={self.cfg.node_list}")
        lines.append("")

        # Module loading
        lines.append("module purge")
        for mod in self.cfg.modules:
            lines.append(f"module load {mod}")
        lines.append("")

        return "\n".join(lines)

    def _of_command(self, cmd: str) -> str:
        """
        Wrap an OpenFOAM command: either inside Singularity or natively.
        """
        if self.cfg.container_path:
            return (
                f'srun singularity exec {self.cfg.container_path} '
                f'bash -c "{self.cfg.of_source_cmd}; {cmd}"'
            )
        else:
            return f"{self.cfg.of_source_cmd}\n{cmd}"

    @staticmethod
    def _mesh_summary_script() -> str:
        # Never fails the job: the logs are enough to parse the finished mesh locally.
        return (
            "python3 parse_mesh_summary.py . "
            "|| echo 'mesh summary step failed; parse the logs locally' | tee mesh_summary_failed"
        )

    def generate_mesh_slurm(
        self,
        local_case_dir: str,
        n_cores: int,
        snappy_overwrite: bool = True,
        collect_mesh_quality_counts: bool = False,
    ) -> str:
        """Write mesh.slurm into the local case directory. Returns the filename."""
        parser_source = Path(__file__).with_name("parse_mesh_summary.py")
        local_path = Path(local_case_dir)
        local_path.mkdir(parents=True, exist_ok=True)
        parser_target = local_path / "parse_mesh_summary.py"
        shutil.copyfile(parser_source, parser_target)
        snappy_flags = "-overwrite -parallel"
        reconstruct_mesh_cmd = "reconstructPar -constant 2>&1 | tee log.reconstructParMesh"
        if not snappy_overwrite:
            snappy_flags = "-parallel"
            reconstruct_mesh_cmd = "bash promote_final_mesh.sh"
            (local_path / "promote_final_mesh.sh").write_text(
                PROMOTE_FINAL_MESH_SCRIPT, encoding="utf-8", newline="\n"
            )
        if collect_mesh_quality_counts:
            (local_path / "mesh_quality_diagnostics.sh").write_text(
                MESH_QUALITY_DIAGNOSTICS_SCRIPT, encoding="utf-8", newline="\n"
            )
        header = self._slurm_header(
            job_name="of_mesh",
            n_tasks=n_cores,          # FIXED: was 1; snappyHexMesh now runs in parallel
            wall_time=self.cfg.max_wall_time_mesh,
            mem_per_cpu=self.cfg.mem_per_cpu,  # FIXED: driven by ClusterConfig (default 30G)
            log_prefix="log_mesh"
        )
        if collect_mesh_quality_counts:
            if self.cfg.container_path:
                checkmesh_command = (
                    f'srun -n 1 singularity exec {self.cfg.container_path} bash -lc \\\n'
                    '    "$OF_CMD && bash mesh_quality_diagnostics.sh"'
                )
            else:
                checkmesh_command = "bash mesh_quality_diagnostics.sh"
        elif self.cfg.container_path:
            checkmesh_command = (
                'srun -n 1 singularity exec {simg} bash -lc \\\n'
                '    "$OF_CMD && checkMesh 2>&1 | tee log.checkMesh || true"'
            )
        else:
            checkmesh_command = "checkMesh 2>&1 | tee log.checkMesh || true"

        if self.cfg.container_path:
            simg = self.cfg.container_path
            of_lib = "/opt/openfoam11/platforms/linux64GccDPInt32Opt/lib"
            # FIXED: OF_CMD stored as bash variable — \$LD_LIBRARY_PATH is escaped so the
            #        variable is expanded at runtime inside the container, not by Python.
            body = f"""
cd "${{SLURM_SUBMIT_DIR:-$PWD}}"
set -e
set -o pipefail
export OMPI_MCA_btl_vader_single_copy_mechanism=none

OF_CMD="export LD_LIBRARY_PATH={of_lib}:\\$LD_LIBRARY_PATH && source /opt/openfoam11/etc/bashrc >/dev/null 2>&1 || source /opt/OpenFOAM/OpenFOAM-11/etc/bashrc >/dev/null 2>&1 || source /usr/lib/openfoam/openfoam11/etc/bashrc >/dev/null 2>&1"

# FIXED: remove old polyMesh and processors to prevent snappyHexMesh from reading old cellLevel
srun -n 1 singularity exec {simg} bash -lc \\
    "$OF_CMD && rm -rf constant/polyMesh processor*"

srun -n 1 singularity exec {simg} bash -lc \\
    "$OF_CMD && echo 'OPENFOAM ENV:' && echo \\"LD_LIBRARY_PATH=\\$LD_LIBRARY_PATH\\" && surfaceFeatures 2>&1 | tee log.surfaceFeatures"

srun -n 1 singularity exec {simg} bash -lc \\
    "$OF_CMD && blockMesh 2>&1 | tee log.blockMesh"

# FIXED: decompose za paralelni snappy
srun -n 1 singularity exec {simg} bash -lc \\
    "$OF_CMD && decomposePar -copyZero 2>&1 | tee log.decomposePar"

# FIXED: paralelni snappyHexMesh — capture exit code explicitly (tee hides mpirun exit code)
mpirun -n {n_cores} singularity exec {simg} bash -lc \\
    "$OF_CMD && snappyHexMesh {snappy_flags} 2>&1" | tee log.snappyHexMesh
SNAPPY_RC=${{PIPESTATUS[0]}}
if [ "$SNAPPY_RC" -ne 0 ]; then
    echo "ERROR: snappyHexMesh exited with code $SNAPPY_RC (SIGFPE/crash). Mesh is invalid."
    exit $SNAPPY_RC
fi

# FIXED: rekonstrukcija mreže za CaseGenerator (OpenFOAM 11 uses reconstructPar for mesh too)
srun -n 1 singularity exec {simg} bash -lc \\
    "$OF_CMD && {reconstruct_mesh_cmd}"

# Quality gate: runner.parse_layer_statistics reads log.checkMesh
# to judge mesh validity; without it every mesh is reported invalid.
{checkmesh_command.format(simg=simg)}

# Layer diagnostics: keep nSurfaceLayers in the master case (never fails the mesh job)
srun -n 1 singularity exec {simg} bash -lc \\
    "$OF_CMD && reconstructPar -latestTime -fields '(nSurfaceLayers)' 2>&1 | tee log.reconstructParLayers || true" || true

# Summary reads the per-processor nSurfaceLayers fields, so it must run before they are deleted
{self._mesh_summary_script()}

# FIXED: pobriši processor dirs
rm -rf processor*

# Verify that polyMesh was actually produced
if [ ! -d constant/polyMesh ] || [ -z "$(ls -A constant/polyMesh 2>/dev/null)" ]; then
    echo "ERROR: constant/polyMesh is missing or empty after snappyHexMesh. Mesh generation failed."
    exit 1
fi

# Preveri layer coverage
if [ -f log.snappyHexMesh ]; then
    grep -i 'layer' log.snappyHexMesh | tail -5 || true
fi

# snappyHexMesh exits 0 even when it never hits the STL and then deletes the empty patch
if grep -A5 "Removing zero-sized patches:" log.snappyHexMesh | grep -q "wing_surface"; then
    echo "ERROR: snappyHexMesh removed empty wing_surface patch (0 surface intersections)."
    echo "The STL does not overlap the mesh. Half-model fluid is y>=0; check STL bounding box."
    exit 1
fi
"""
        else:
            body = f"""
cd "${{SLURM_SUBMIT_DIR:-$PWD}}"
set -e
set -o pipefail
{self.cfg.of_source_cmd}

# FIXED: remove old polyMesh and processors to prevent snappyHexMesh from reading old cellLevel
rm -rf constant/polyMesh processor*

surfaceFeatures 2>&1 | tee log.surfaceFeatures    # serial, fast
blockMesh 2>&1 | tee log.blockMesh                # serial, fast

# FIXED: decompose za paralelni snappyHexMesh
decomposePar -copyZero 2>&1 | tee log.decomposePar

# FIXED: paralelni snappyHexMesh — capture exit code explicitly (tee hides mpirun exit code)
mpirun -np {n_cores} snappyHexMesh {snappy_flags} 2>&1 | tee log.snappyHexMesh
SNAPPY_RC=${{PIPESTATUS[0]}}
if [ "$SNAPPY_RC" -ne 0 ]; then
    echo "ERROR: snappyHexMesh exited with code $SNAPPY_RC (SIGFPE/crash). Mesh is invalid."
    exit $SNAPPY_RC
fi

# FIXED: rekonstrukcija mreže za CaseGenerator
{reconstruct_mesh_cmd}

# Quality gate: runner.parse_layer_statistics reads log.checkMesh
# to judge mesh validity; without it every mesh is reported invalid.
{checkmesh_command}

# Layer diagnostics: keep nSurfaceLayers in the master case (never fails the mesh job)
reconstructPar -latestTime -fields '(nSurfaceLayers)' 2>&1 | tee log.reconstructParLayers || true

# Summary reads the per-processor nSurfaceLayers fields, so it must run before they are deleted
{self._mesh_summary_script()}

# FIXED: pobriši processor dirs pred solver decomposition
rm -rf processor*

# Verify that polyMesh was actually produced
if [ ! -d constant/polyMesh ] || [ -z "$(ls -A constant/polyMesh 2>/dev/null)" ]; then
    echo "ERROR: constant/polyMesh is missing or empty after snappyHexMesh. Mesh generation failed."
    exit 1
fi

# Preveri layer coverage
if [ -f log.snappyHexMesh ]; then
    grep -i 'layer' log.snappyHexMesh | tail -5 || true
fi

# snappyHexMesh exits 0 even when it never hits the STL and then deletes the empty patch
if grep -A5 "Removing zero-sized patches:" log.snappyHexMesh | grep -q "wing_surface"; then
    echo "ERROR: snappyHexMesh removed empty wing_surface patch (0 surface intersections)."
    echo "The STL does not overlap the mesh. Half-model fluid is y>=0; check STL bounding box."
    exit 1
fi
"""

        content = header + body
        script_path = os.path.join(local_case_dir, "mesh.slurm")
        with open(script_path, 'w', newline='\n', encoding='utf-8') as f:  # FIXED: explicit UTF-8
            f.write(content)
        return "mesh.slurm"


    def generate_solve_slurm(
        self,
        local_case_dir: str,
        n_cores: int,
        aoa: float,
        master_mesh_dir: str | None = None,
    ) -> str:
        """Write solve.slurm into the local case directory."""
        header = self._slurm_header(
            job_name=f"of_aoa{aoa:.0f}",
            n_tasks=n_cores,
            wall_time=self.cfg.max_wall_time_solve,
            mem_per_cpu=self.cfg.mem_per_cpu,
            log_prefix="log_solve"
        )

        solver = self.cfg.solver_cmd

        mesh_source = (
            f"{shlex.quote(master_mesh_dir.rstrip('/') + '/constant/polyMesh')}"
            if master_mesh_dir
            else "../base_mesh/constant/polyMesh"
        )

        if self.cfg.container_path:
            simg = self.cfg.container_path
            of_lib = "/opt/openfoam11/platforms/linux64GccDPInt32Opt/lib"
            
            body = f"""
cd "${{SLURM_SUBMIT_DIR:-$PWD}}"
set -e
set -o pipefail
export OMPI_MCA_btl_vader_single_copy_mechanism=none

OF_CMD="export LD_LIBRARY_PATH={of_lib}:\\$LD_LIBRARY_PATH && source /opt/openfoam11/etc/bashrc >/dev/null 2>&1 || source /opt/OpenFOAM/OpenFOAM-11/etc/bashrc >/dev/null 2>&1 || source /usr/lib/openfoam/openfoam11/etc/bashrc >/dev/null 2>&1"

# Link or copy polyMesh from base_mesh if not present in this solver case directory
if [ ! -d constant/polyMesh ]; then
    if [ -d {mesh_source} ]; then
        echo "Copying polyMesh from {mesh_source}..."
        cp -r {mesh_source} constant/
    else
        echo "ERROR: constant/polyMesh missing and ../base_mesh/constant/polyMesh not found!"
        exit 1
    fi
fi

# Decompose
srun -n 1 singularity exec {simg} bash -lc "$OF_CMD && decomposePar -force 2>&1 | tee log.decomposePar"

# Solve in parallel (FIXED: added -n {n_cores})
mpirun -n {n_cores} singularity exec {simg} bash -lc "$OF_CMD && {solver} -parallel 2>&1 | tee log.solve"

# Reconstruct
srun -n 1 singularity exec {simg} bash -lc "$OF_CMD && reconstructPar -latestTime 2>&1 | tee log.reconstructPar"

# FIXED: manually merge postProcessing from processors just in case uncollated didn't write globally
mkdir -p postProcessing/forceCoeffs/0
for proc in processor*/postProcessing/forceCoeffs/0/coefficient.dat; do
    if [ -f "$proc" ]; then
        cat "$proc" >> postProcessing/forceCoeffs/0/coefficient.dat
    fi
done
# Same for forceCoeffs.dat if it exists
for proc in processor*/postProcessing/forceCoeffs/0/forceCoeffs.dat; do
    if [ -f "$proc" ]; then
        cat "$proc" >> postProcessing/forceCoeffs/0/forceCoeffs.dat
    fi
done
"""
        else:
            body = f"""
cd "${{SLURM_SUBMIT_DIR:-$PWD}}"
set -e
set -o pipefail
{self.cfg.of_source_cmd}

export OMPI_MCA_btl_vader_single_copy_mechanism=none

# Link or copy polyMesh from base_mesh if not present in this solver case directory
if [ ! -d constant/polyMesh ]; then
    if [ -d {mesh_source} ]; then
        echo "Copying polyMesh from {mesh_source}..."
        cp -r {mesh_source} constant/
    else
        echo "ERROR: constant/polyMesh missing and ../base_mesh/constant/polyMesh not found!"
        exit 1
    fi
fi

echo "Decomposing for AoA {aoa}..."
decomposePar -force 2>&1 | tee log.decomposePar

echo "Running {solver} in parallel ({n_cores} cores)..."
mpirun -np {n_cores} {solver} -parallel 2>&1 | tee log.{solver}

echo "Reconstructing..."
reconstructPar -latestTime 2>&1 | tee log.reconstructPar

echo "Solver complete for AoA {aoa}."
"""

        content = header + body
        script_path = os.path.join(local_case_dir, "solve.slurm")
        with open(script_path, 'w', newline='\n') as f:
            f.write(content)
        return "solve.slurm"

    # ── High-Level Orchestration ─────────────────────────────────────────

    def submit_mesh_remote(
        self,
        local_base_dir: str,
        remote_base_dir: str,
        n_cores: int,
        snappy_overwrite: bool = True,
        collect_mesh_quality_counts: bool = False,
    ) -> Optional[str]:
        """Upload a master mesh case and submit its single SLURM mesh job."""
        self.generate_mesh_slurm(
            local_base_dir,
            n_cores,
            snappy_overwrite,
            collect_mesh_quality_counts,
        )
        if not self.upload_case(local_base_dir, remote_base_dir):
            return None
        return self.submit_job(remote_base_dir, "mesh.slurm")

    def finish_mesh_remote(
        self,
        local_base_dir: str,
        remote_base_dir: str,
        job_id: str,
        download_poly_mesh: bool = False,
        collect_mesh_quality_counts: bool = False,
    ) -> bool:
        """Wait for the master mesh job and download its compact reports."""
        if not self.wait_for_job(job_id, phase_name="mesh"):
            return False

        # Download summary and logs first (polyMesh is only downloaded when accepted/requested)
        self.download_dir(f"{remote_base_dir}/mesh_summary.json", os.path.join(local_base_dir, "mesh_summary.json"))
        self.download_dir(f"{remote_base_dir}/log_mesh.out", os.path.join(local_base_dir, "log_mesh.out"))
        self.download_dir(f"{remote_base_dir}/log_mesh.err", os.path.join(local_base_dir, "log_mesh.err"))
        self.download_dir(f"{remote_base_dir}/log.snappyHexMesh", os.path.join(local_base_dir, "log.snappyHexMesh"))
        self.download_dir(f"{remote_base_dir}/log.blockMesh", os.path.join(local_base_dir, "log.blockMesh"))
        # Quality gate: parse_layer_statistics reads log.checkMesh
        self.download_dir(f"{remote_base_dir}/log.checkMesh", os.path.join(local_base_dir, "log.checkMesh"))
        if collect_mesh_quality_counts:
            for name in ("log.meshQualityCounts", "log.meshQualityDict", "log.checkMeshFields"):
                self.download_dir(f"{remote_base_dir}/{name}", os.path.join(local_base_dir, name))

        # Check if remote polyMesh exists
        remote_poly = f"{remote_base_dir}/constant/polyMesh"
        check_result = self.run_remote(f"ls -d {remote_poly}")
        if check_result.returncode != 0:
            logger.error(f"Remote polyMesh directory not found: {remote_poly}")
            logger.error(f"Check output: {check_result.stderr}")

            debug_result = self.run_remote(
                f"cd {remote_base_dir} && pwd && ls -la && ls -la constant 2>/dev/null || true && "
                f"[ -f log_mesh.out ] && echo '--- log_mesh.out ---' && tail -n 50 log_mesh.out || true && "
                f"[ -f log_mesh.err ] && echo '--- log_mesh.err ---' && tail -n 50 log_mesh.err || true"
            )
            if debug_result:
                logger.error("Remote case directory listing and SLURM log preview:\n" + debug_result.stdout)
                if debug_result.stderr:
                    logger.error("Remote debug stderr:\n" + debug_result.stderr)
            return False

        if download_poly_mesh:
            return self.download_poly_mesh(remote_base_dir, local_base_dir)

        return True

    def run_mesh_remote(self, local_base_dir: str, remote_base_dir: str, n_cores: int, download_poly_mesh: bool = False) -> bool:
        """Compatibility wrapper that submits and waits for one master mesh job."""
        job_id = self.submit_mesh_remote(local_base_dir, remote_base_dir, n_cores)
        return bool(
            job_id
            and self.finish_mesh_remote(
                local_base_dir, remote_base_dir, job_id, download_poly_mesh
            )
        )

    def run_case_remote(self, local_case_dir: str, remote_case_dir: str,
                        n_cores: int, aoa: float,
                        master_mesh_dir: str | None = None,
                        dependency_job_id: str | None = None) -> bool:
        """Upload solver case, run, download postProcessing."""
        self.generate_solve_slurm(local_case_dir, n_cores, aoa, master_mesh_dir)

        if not self.upload_case(local_case_dir, remote_case_dir):
            return False

        job_id = self.submit_job(
            remote_case_dir,
            "solve.slurm",
            dependency=dependency_job_id,
        )
        if not job_id:
            return False

        if not self.wait_for_job(job_id, phase_name=f"solve_aoa{aoa:.0f}"):
            return False

        # Download postProcessing (force coefficients)
        remote_pp = f"{remote_case_dir}/postProcessing"
        local_pp = os.path.join(local_case_dir, "postProcessing")
        if os.path.exists(local_pp):
            import shutil
            shutil.rmtree(local_pp)

        # Download Solve logs
        self.download_dir(f"{remote_case_dir}/log_solve.out", os.path.join(local_case_dir, "log_solve.out"))
        self.download_dir(f"{remote_case_dir}/log_solve.err", os.path.join(local_case_dir, "log_solve.err"))

        return self.download_dir(remote_pp, local_pp)
