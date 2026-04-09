import os
import shutil
import math

class MeshGenerator:
    """
    Generates the base OpenFOAM mesh and configuration files.
    This is intended to be run once per geometry.
    """
    def __init__(self, base_dir, stl_info):
        self.base_dir = base_dir
        # stl_info can be a string (path to single STL) or a dict with 'surface', 'root', and 'addLayers'
        if isinstance(stl_info, str):
            self.stl_surface = stl_info
            self.stl_root = None
            self.add_layers = False
        else:
            self.stl_surface = stl_info.get('surface')
            self.stl_root = stl_info.get('root')
            self.add_layers = stl_info.get('addLayers', False)

    def generate(self, mesh_settings, n_cores=32, nu=1.5e-05):
        """Creates the base case directory and writes all meshing-related files."""
        self.n_cores = n_cores
        self.mesh_settings = mesh_settings
        self.nu = nu
        
        self._create_directory_structure()
        self._copy_geometry()
        self._write_mesh_configs()
        self._write_allmesh_script()

    def _create_directory_structure(self):
        folders = [
            os.path.join(self.base_dir, "constant", "triSurface"),
            os.path.join(self.base_dir, "system")
        ]
        for folder in folders:
            os.makedirs(folder, exist_ok=True)

    def _copy_geometry(self):
        # Always copy the main surface
        dest_surface = os.path.join(self.base_dir, "constant", "triSurface", "wing_surface.stl")
        if self.stl_surface and os.path.exists(self.stl_surface):
            if os.path.abspath(self.stl_surface) != os.path.abspath(dest_surface):
                shutil.copy(self.stl_surface, dest_surface)
        
        # Copy the root cap if it exists
        if self.stl_root and os.path.exists(self.stl_root):
            dest_root = os.path.join(self.base_dir, "constant", "triSurface", "wing_root.stl")
            if os.path.abspath(self.stl_root) != os.path.abspath(dest_root):
                shutil.copy(self.stl_root, dest_root)
        
        # Keep wing.stl symlink or copy for backward compatibility if needed, 
        # but templates will now use wing_surface.stl and wing_root.stl

    def _write_mesh_configs(self):
        # Use templates from CaseGenerator for consistency
        self._write_file("constant/turbulenceProperties", CaseGenerator.TURBULENCE_PROPERTIES_TEMPLATE)
        self._write_file("constant/transportProperties", CaseGenerator.TRANSPORT_PROPERTIES_TEMPLATE.format(nu=self.nu))
        
        block_content = CaseGenerator.BLOCK_MESH_DICT_TEMPLATE.format(
            nx=self.mesh_settings['nx'], 
            ny=self.mesh_settings['ny'], 
            nz=self.mesh_settings['nz']
        )
        snappy_content = CaseGenerator.SNAPPY_HEX_MESH_DICT_TEMPLATE.format(
            ref_min=self.mesh_settings['ref_min'],
            ref_max=self.mesh_settings['ref_max'],
            ref_feature=int(self.mesh_settings.get('ref_feature', 4)),
            add_layers="true" if self.add_layers else "false"
        )
        decompose_content = CaseGenerator.DECOMPOSE_PAR_DICT_TEMPLATE.format(n_cores=self.n_cores)
        
        self._write_file("system/blockMeshDict", block_content)
        self._write_file("system/snappyHexMeshDict", snappy_content)
        self._write_file("system/surfaceFeatureExtractDict", CaseGenerator.SURFACE_FEATURE_EXTRACT_DICT_TEMPLATE)
        self._write_file("system/fvSchemes", CaseGenerator.FV_SCHEMES_TEMPLATE)
        self._write_file("system/fvSolution", CaseGenerator.FV_SOLUTION_TEMPLATE)
        self._write_file("system/decomposeParDict", decompose_content)
        
        # Minimal controlDict for meshing
        self._write_file("system/controlDict", r"""/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Web:      www.OpenFOAM.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/

FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      controlDict;
}}

application     simpleFoam;
startTime       0;
stopAt          endTime;
endTime         {end_time};
deltaT          1;
writeControl    timeStep;
writeInterval   1;
""".format(end_time=0))

    def _write_allmesh_script(self):
        script = f"""#!/bin/bash
cd "$(dirname "$0")" || exit
source /opt/OpenFOAM/OpenFOAM-v2012/etc/bashrc || source /opt/openfoam2012/etc/bashrc || source /usr/lib/openfoam/openfoam2012/etc/bashrc || echo "Warning: OpenFOAM bashrc not found"

set -e
set -o pipefail
surfaceFeatureExtract | tee log.surfaceFeatureExtract
blockMesh | tee log.blockMesh
# Serial snappyHexMesh writes directly to constant/polyMesh. Parallel snappy requires
# processor0..N from decomposePar; on WSL + /mnt/c/ decomposePar/MPI often leaves no
# processor dirs (or MPI cannot open them), causing "cannot open case directory processor0".
snappyHexMesh -overwrite | tee log.snappyHexMesh
# Verify layer inflation
if grep -q "Overall layer coverage" log.snappyHexMesh; then
    grep "Overall layer coverage" log.snappyHexMesh
fi
rm -rf processor*
"""
        script_path = os.path.join(self.base_dir, "Allmesh")
        with open(script_path, 'w', newline='\n') as f:
            f.write(script)
        os.chmod(script_path, 0o755)

    def _write_file(self, relative_path, content):
        path = os.path.join(self.base_dir, relative_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline='\n') as f:
            f.write(content)

class CaseGenerator:
    """
    Generates an OpenFOAM case directory structure and configuration files
    based on the provided templates and user inputs.
    """

    # Templates based on the WSL wingCase example
    CONTROL_DICT_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Web:      www.OpenFOAM.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/

FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      controlDict;
}}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

application     simpleFoam;

fileHandler     collated;

startFrom       startTime;
startTime       0;

stopAt          endTime;
endTime         {end_time};

deltaT          1;

writeControl    timeStep;
writeInterval   100;

purgeWrite      0;

writeFormat     binary;
writePrecision  8;
writeCompression off;

timeFormat      general;
timePrecision   6;

runTimeModifiable true;

functions
{{
    forceCoeffs
    {{
        type            forceCoeffs;
        libs            ("libforces.so");

        patches         (wing_surface);
        rho             rhoInf;           
        rhoInf          {rho};         
 
        liftDir         {lift_dir};       
        dragDir         {drag_dir};
        pitchAxis       (0 1 0);       
 
        magUInf         {velocity_mag};            
        lRef            {l_ref};             
        Aref            {a_ref};           
 
        origin          (0 0 0);       
 
        writeControl    timeStep;
        writeInterval   1;
        log             true;
        CofR            (0 0 0);       
    }}
}}
// ************************************************************************* //
"""

    FV_SCHEMES_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Web:      www.OpenFOAM.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/

FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      fvSchemes;
}

ddtSchemes
{
    default         steadyState;
}

gradSchemes
{
    default         Gauss linear;
    grad(U)         cellLimited Gauss linear 1.0;
}

divSchemes
{
    div(phi,U)                  Gauss upwind;
    div(phi,k)                  Gauss upwind;
    div(phi,omega)              Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}

laplacianSchemes
{
    default         Gauss linear corrected;
}

interpolationSchemes
{
    default         linear;
}

snGradSchemes
{
    default         corrected;
}

wallDist
{
    method          meshWave;
}
"""

    FV_SOLUTION_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Web:      www.OpenFOAM.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/

FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      fvSolution;
}

solvers
{
    p
    {
        solver                  GAMG;
        tolerance               1e-7;
        relTol                  0.1;
        smoother                GaussSeidel;
        nPreSweeps              0;
        nPostSweeps             2;
        cacheAgglomeration      true;
        nCellsInCoarsestLevel   20;
        agglomerator            faceAreaPair;
        mergeLevels             1;
    }

    U
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0.1;
    }

    k
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0.1;
    }

    omega
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0.1;
    }
}

SIMPLE
{
    nNonOrthogonalCorrectors 0;
    consistent              yes;
    
    pRefCell 0;
    pRefValue 0;
 
    residualControl
    {
        U       1e-5;
        p       1e-4;
        k       1e-5;
        omega   1e-5;
    }
}

relaxationFactors
{
    fields
    {
        p   0.3;
    }
    equations
    {
        U       0.7;
        k       0.7;
        omega   0.7;
    }
}
"""

    BLOCK_MESH_DICT_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Web:      www.OpenFOAM.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/

FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      blockMeshDict;
}}

convertToMeters 1;

vertices
(
    (-15  0 -20)
    ( 60  0 -20)
    ( 60 20 -20)
    (-15 20 -20)
    (-15  0  20)
    ( 60  0  20)
    ( 60 20  20)
    (-15 20  20)
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1)
);

edges ();

boundary
(
    inlet
    {{
        type patch;
        faces ((0 4 7 3));
    }}
    outlet
    {{
        type patch;
        faces ((1 2 6 5));
    }}
    symmetry
    {{
        type symmetry;
        faces ((0 1 5 4));
    }}
    farfield
    {{
        type patch;
        faces 
        (
            (3 7 6 2)
            (4 5 6 7)
            (0 1 2 3)
        );
    }}
);

mergePatchPairs ();
"""

    SNAPPY_HEX_MESH_DICT_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Web:      www.OpenFOAM.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/

FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      snappyHexMeshDict;
}}

castellatedMesh true;
snap            true;
addLayers       {add_layers};

geometry
{{
    wing_surface.stl
    {{
        type triSurfaceMesh;
        name wing_surface;
    }}
    
    wing_root.stl
    {{
        type triSurfaceMesh;
        name wing_root;
    }}

    refinementBox
    {{
        type searchableBox;
        min ( -2.0 -1.0 -1.0 );
        max ( 12.0 8.0  1.0 );
    }}
}}

castellatedMeshControls
{{
    maxLocalCells       500000;
    maxGlobalCells      8000000;
    minRefinementCells  1;
    nCellsBetweenLevels 2;

    resolveFeatureAngle 30;

    features
    (
        {{
            file "wing_surface.eMesh";
            level {ref_feature};
        }}
    );

    refinementSurfaces
    {{
        wing_surface
        {{
            level ({ref_min} {ref_max});
            patchInfo
            {{
                type wall;
            }}
        }}
        wing_root
        {{
            level ({ref_min} {ref_min});
            patchInfo
            {{
                type symmetry;
            }}
        }}
    }}

    refinementRegions
    {{
        refinementBox
        {{
            mode inside;
            levels ((1E15 2));
        }}
    }}

    // Fluid point upstream of wing (STL x>=0) and outside triSurface; symmetry mesh is y>=0.
    locationInMesh (-3 2 0);

    allowFreeStandingZoneFaces true;
}}

snapControls
{{
    nSmoothPatch        3;
    tolerance           2.0;
    nSolveIter          30;
    nRelaxIter          5;
    nFeatureSnapIter    10;
    implicitFeatureSnap false;
    explicitFeatureSnap true;
    multiRegionFeatureSnap false;
}}

addLayersControls
{{
    relativeSizes       true;
    layers
    {{
        wing_surface
        {{
            nSurfaceLayers 5;
        }}
    }}

    expansionRatio      1.2;
    finalLayerThickness 0.5;
    minThickness        0.25;
    nGrow               0;
    featureAngle        60;
    slipFeatureAngle    30;
    nLayerIter          50;
    nRelaxIter          5;
    nSmoothSurfaceNormals 1;
    nSmoothNormals      3;
    nSmoothThickness    10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedianAxisAngle  90;
    nBufferCellsNoExtrude 0;
}}

meshQualityControls
{{
    maxNonOrtho         65;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave          80;
    minVol              1e-13;
    minTetQuality       1e-9;
    minArea             -1;
    minTwist            0.05;
    minDeterminant      0.001;
    minFaceWeight       0.02;
    minVolRatio         0.01;
    minTriangleTwist    -1;
    
    nSmoothScale 4;
    errorReduction 0.75;

    relaxed
    {{
        maxNonOrtho     75;
    }}
}}

writeFlags
(
    scalarLevels
    layerSets
    layerFields
);

mergeTolerance 1e-6;
"""

    U_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Web:      www.OpenFOAM.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/

FoamFile
{{
    version     2.0;
    format      ascii;
    class       volVectorField;
    location    "0";
    object      U;
}}

dimensions      [0 1 -1 0 0 0 0];

internalField   uniform ({vx} {vy} {vz});

boundaryField
{{
    inlet
    {{
        type            fixedValue;
        value           uniform ({vx} {vy} {vz});
    }}

    outlet
    {{
        type            zeroGradient;
    }}

    symmetry
    {{
        type            symmetry;
    }}

    farfield
    {{
        type            freestream;
        freestreamValue uniform ({vx} {vy} {vz});
    }}

    wing_surface
    {{
        type            noSlip;
    }}

    wing_root
    {{
        type            symmetry;
    }}

    "(procBoundary.*|patch.*)"
    {{
        type            processor;
    }}
}}
"""

    P_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Web:      www.OpenFOAM.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/

FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    location    "0";
    object      p;
}

dimensions      [0 2 -2 0 0 0 0];

internalField   uniform 0;

boundaryField
{
    inlet
    {
        type            zeroGradient;
    }

    outlet
    {
        type            fixedValue;
        value           uniform 0;
    }

    symmetry
    {
        type            symmetry;
    }

    farfield
    {
        type            freestreamPressure;
        freestreamValue uniform 0;
    }

    wing_surface
    {
        type            zeroGradient;
    }

    wing_root
    {
        type            symmetry;
    }

    "(procBoundary.*|patch.*)"
    {
        type            processor;
    }
}
"""

    K_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Web:      www.OpenFOAM.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/

FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    location    "0";
    object      k;
}

dimensions      [0 2 -2 0 0 0 0];

internalField   uniform 0.15;

boundaryField
{
    inlet
    {
        type            fixedValue;
        value           uniform 0.15;
    }

    outlet
    {
        type            zeroGradient;
    }

    symmetry
    {
        type            symmetry;
    }

    farfield
    {
        type            zeroGradient;
    }

    wing_surface
    {
        type            kqRWallFunction;
        value           uniform 0.15;
    }

    wing_root
    {
        type            symmetry;
    }

    "(procBoundary.*|patch.*)"
    {
        type            processor;
    }
}
"""

    OMEGA_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Web:      www.OpenFOAM.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/

FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    location    "0";
    object      omega;
}

dimensions      [0 0 -1 0 0 0 0];

internalField   uniform 200;

boundaryField
{
    inlet
    {
        type            fixedValue;
        value           uniform 200;
    }

    outlet
    {
        type            zeroGradient;
    }

    symmetry
    {
        type            symmetry;
    }

    farfield
    {
        type            zeroGradient;
    }

    wing_surface
    {
        type            omegaWallFunction;
        value           uniform 200;
    }

    wing_root
    {
        type            symmetry;
    }

    "(procBoundary.*|patch.*)"
    {
        type            processor;
    }
}
"""

    TURBULENCE_PROPERTIES_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Web:      www.OpenFOAM.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/

FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "constant";
    object      turbulenceProperties;
}

simulationType RAS;

RAS
{
    RASModel        kOmegaSST;
    turbulence      on;
    printCoeffs     on;
}
"""
    
    TRANSPORT_PROPERTIES_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Web:      www.OpenFOAM.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/

FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "constant";
    object      transportProperties;
}}

transportModel  Newtonian;

nu              [0 2 -1 0 0 0 0] {nu};
"""
    
    NUT_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Web:      www.OpenFOAM.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/

FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    location    "0";
    object      nut;
}

dimensions      [0 2 -1 0 0 0 0];

internalField   uniform 0;

boundaryField
{
    inlet
    {
        type            calculated;
        value           uniform 0;
    }

    outlet
    {
        type            calculated;
        value           uniform 0;
    }

    symmetry
    {
        type            symmetry;
    }

    farfield
    {
        type            calculated;
        value           uniform 0;
    }

    wing_surface
    {
        type            nutkWallFunction;
        value           uniform 0;
    }

    wing_root
    {
        type            symmetry;
    }

    "(procBoundary.*|patch.*)"
    {
        type            processor;
    }
}
"""
    
    DECOMPOSE_PAR_DICT_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Web:      www.OpenFOAM.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      decomposeParDict;
}}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

numberOfSubdomains {n_cores};

method          scotch;
"""

    SURFACE_FEATURE_EXTRACT_DICT_TEMPLATE = r"""/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\    /   O peration     | Version:  v2012                                 |
|   \\  /    A nd           | Web:      www.OpenFOAM.com                      |
|    \\/     M anipulation  |                                                 |
\*---------------------------------------------------------------------------*/

FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    location    "system";
    object      surfaceFeatureExtractDict;
}

wing_surface.stl
{
    extractionMethod    extractFromSurface;
    
    extractFromSurfaceCoeffs
    {
        includedAngle   150;
    }
    
    writeObj            yes;
}
"""

    def __init__(self, base_dir, case_dir):
        self.base_dir = base_dir
        self.case_dir = case_dir

    def generate_case(self, aoa=0.0, velocity_mag=10.0, rho=1.225, nu=1.5e-05, mesh_settings=None, solver_settings=None, ref_area=0.3889, ref_length=0.4, n_cores=32):
        """
        Creates the case directory by cloning the base mesh and writing solver files.
        """
        self.n_cores = n_cores
        self.aoa = aoa
        self.velocity_mag = velocity_mag
        self.ref_area = ref_area
        self.ref_length = ref_length
        self.rho = rho
        self.nu = nu
        self.solver_settings = solver_settings or {'end_time': 3000}
        
        self._create_directory_structure()
        self._clone_mesh()
        self._write_0_folder(aoa, velocity_mag)
        self._write_constant_folder()
        self._write_system_folder()
        self.generate_allrun_script()

    def _create_directory_structure(self):
        # Always clear the '0' folder to prevent stale fields (like cellLevel) from previous runs
        zero_folder = os.path.join(self.case_dir, "0")
        if os.path.exists(zero_folder):
            shutil.rmtree(zero_folder)
            
        folders = [
            zero_folder,
            os.path.join(self.case_dir, "constant"),
            os.path.join(self.case_dir, "system")
        ]
        for folder in folders:
            os.makedirs(folder, exist_ok=True)

    def _clone_mesh(self):
        """Copies the polyMesh and essential system files from base_dir."""
        # Check if base mesh exists
        src_mesh = os.path.join(self.base_dir, "constant", "polyMesh")
        if not os.path.exists(src_mesh):
            raise FileNotFoundError(f"Base mesh not found at {src_mesh}. Please run ./Allmesh in the base directory first.")
            
        # Copy mesh
        dst_mesh = os.path.join(self.case_dir, "constant", "polyMesh")
        if os.path.exists(dst_mesh):
            shutil.rmtree(dst_mesh)
        shutil.copytree(src_mesh, dst_mesh)

        # Copy triSurface (required for some functionObjects or tools)
        src_tri = os.path.join(self.base_dir, "constant", "triSurface")
        dst_tri = os.path.join(self.case_dir, "constant", "triSurface")
        if os.path.exists(dst_tri):
            shutil.rmtree(dst_tri)
        shutil.copytree(src_tri, dst_tri)

        # Copy essential system files
        sys_files = [
            "fvSchemes", "fvSolution", "decomposeParDict", "surfaceFeatureExtractDict"
        ]
        for f in sys_files:
            src = os.path.join(self.base_dir, "system", f)
            dst = os.path.join(self.case_dir, "system", f)
            if os.path.exists(src):
                shutil.copy(src, dst)

    def _write_0_folder(self, aoa, velocity_mag):
        """Writes initial conditions U, p, k, omega."""
        rad = math.radians(aoa)
        vx = velocity_mag * math.cos(rad)
        vy = 0.0
        vz = velocity_mag * math.sin(rad)
        
        u_content = self.U_TEMPLATE.format(vx=vx, vy=vy, vz=vz)
        
        self._write_file("0/U", u_content)
        self._write_file("0/p", self.P_TEMPLATE)
        self._write_file("0/k", self.K_TEMPLATE)
        self._write_file("0/omega", self.OMEGA_TEMPLATE)
        self._write_file("0/nut", self.NUT_TEMPLATE)

    def _write_constant_folder(self):
        self._write_file("constant/turbulenceProperties", self.TURBULENCE_PROPERTIES_TEMPLATE)
        transport_content = self.TRANSPORT_PROPERTIES_TEMPLATE.format(nu=self.nu)
        self._write_file("constant/transportProperties", transport_content)

    def _write_system_folder(self):
        # Only write controlDict (and others if they changed, though the plan says only controlDict)
        rad = math.radians(self.aoa)
        drag_dir = f"({math.cos(rad):.6f} 0.0 {math.sin(rad):.6f})"
        lift_dir = f"({-math.sin(rad):.6f} 0.0 {math.cos(rad):.6f})"

        control_content = self.CONTROL_DICT_TEMPLATE.format(
            end_time=self.solver_settings['end_time'],
            velocity_mag=self.velocity_mag,
            l_ref=self.ref_length,
            a_ref=self.ref_area,
            lift_dir=lift_dir,
            drag_dir=drag_dir,
            rho=self.rho
        )
        self._write_file("system/controlDict", control_content)

    def _write_file(self, relative_path, content):
        path = os.path.join(self.case_dir, relative_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline='\n') as f:
            f.write(content)

    def generate_allrun_script(self):
        """
        Generate Allrun script for solver execution only
        """
        script = f"""#!/bin/bash
cd "$(dirname "$0")" || exit
source /opt/OpenFOAM/OpenFOAM-v2012/etc/bashrc || source /opt/openfoam2012/etc/bashrc || source /usr/lib/openfoam/openfoam2012/etc/bashrc || echo "Warning: OpenFOAM bashrc not found"

set -e
set -o pipefail
echo "Starting simulation for AoA {self.aoa}..."
rm -rf processor*
decomposePar -force | tee log.decomposePar
mpirun -np {self.n_cores} simpleFoam -parallel | tee log.simpleFoam
reconstructPar -latestTime | tee log.reconstructPar
echo "Simulation complete!"
"""
        
        script_path = os.path.join(self.case_dir, "Allrun")
        with open(script_path, 'w', newline='\n') as f:
            f.write(script)
        
        # Make executable
        os.chmod(script_path, 0o755)
        
        return script_path


def run_polar(stl_path, base_dir, output_dir, angles, velocity, rho, nu, ref_area, ref_length, n_cores=32, mesh_settings=None, solver_settings=None):
    """
    Orchestrates a full polar sweep by generating the mesh once and reusing it.
    """
    # 1. Generate Base Mesh
    print(f"--- Step 1: Generating Base Mesh in {base_dir} ---")
    mesher = MeshGenerator(base_dir, stl_path)
    default_mesh = {
        'nx': 96, 'ny': 40, 'nz': 48,
        'ref_min': 3, 'ref_max': 5,
        'ref_feature': 4,
    }
    mesher.generate(mesh_settings or default_mesh, n_cores=n_cores, nu=nu)
    
    print(f"\nBASE CASE READY at: {base_dir}")
    print("ACTION REQUIRED: Please go to the base directory in WSL and run: ./Allmesh")
    input("After Allmesh finishes successfully, press Enter here to continue with solver setup...")

    # 2. Generate AoA Cases
    print(f"\n--- Step 2: Generating {len(angles)} AoA Case(s) ---")
    for aoa in angles:
        case_name = f"case_aoa_{aoa:.1f}"
        case_dir = os.path.join(output_dir, case_name)
        print(f"  > Setting up {case_name}...")
        
        generator = CaseGenerator(base_dir, case_dir)
        generator.generate_case(
            aoa=aoa,
            velocity_mag=velocity,
            rho=rho,
            nu=nu,
            solver_settings=solver_settings,
            ref_area=ref_area,
            ref_length=ref_length,
            n_cores=n_cores
        )
    
    print("\nAll cases generated. You can now run ./Allrun in each case directory.")

def generate_case(case_dir, stl_file, velocity, alpha, rho, nu, 
                  reference_area, reference_length, n_cores=32):
    """
    Top-level wrapper. Now calls run_polar for a single-angle sweep for compatibility.
    """
    # For backward compatibility, we treat this as a single-point polar
    base_dir = os.path.join(os.path.dirname(case_dir), "base_mesh")
    output_dir = os.path.dirname(case_dir)
    run_polar(
        stl_path=stl_file,
        base_dir=base_dir,
        output_dir=output_dir,
        angles=[alpha],
        velocity=velocity,
        rho=rho,
        nu=nu,
        ref_area=reference_area,
        ref_length=reference_length,
        n_cores=n_cores
    )
