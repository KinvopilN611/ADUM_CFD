import os
import shutil
import math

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

startFrom       latestTime;
startTime       0;

stopAt          endTime;
endTime         {end_time};

deltaT          1;

writeControl    timeStep;
writeInterval   100;

purgeWrite      0;

writeFormat     ascii;
writePrecision  6;
writeCompression off;

timeFormat      general;
timePrecision   6;

runTimeModifiable true;

functions
{{
    forceCoeffs
    {{
        type            forceCoeffs;
        libs            ("libforces.so" "libforceCoeffs.so");

        patches         (wing);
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
    (-5  0 -15)
    (50  0 -15)
    (50 15 -15)
    (-5 15 -15)
    (-5  0  15)
    (50  0  15)
    (50 15  15)
    (-5 15  15)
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
        type symmetryPlane;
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
addLayers       false;

geometry
{{
    wing.stl
    {{
        type triSurfaceMesh;
        name wing;
    }}

    refinementBox
    {{
        type searchableBox;
        min ( -5 0 -10 );
        max ( 15 15  10 );
    }}
}}

castellatedMeshControls
{{
    maxLocalCells       100000;
    maxGlobalCells      1000000;
    minRefinementCells  1;
    nCellsBetweenLevels 2;

    resolveFeatureAngle 30;

    features ();

    refinementSurfaces
    {{
        wing
        {{
            level ({ref_min} {ref_max});
            patchInfo
            {{
                type wall;
            }}
        }}
    }}

    refinementRegions
    {{
        refinementBox
        {{
            mode inside;
            levels ((1E15 1));
        }}
    }}

    locationInMesh (-2 10 5);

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
        wing
        {{
            nSurfaceLayers 3;
        }}
    }}

    expansionRatio      1.2;
    finalLayerThickness 0.3;
    minThickness        0.1;
    nGrow               0;
    featureAngle        60;
    slipFeatureAngle    30;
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
        type            symmetryPlane;
    }}

    farfield
    {{
        type            slip;
    }}

    wing
    {{
        type            noSlip;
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
        type            symmetryPlane;
    }

    farfield
    {
        type            zeroGradient;
    }

    wing
    {
        type            zeroGradient;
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

internalField   uniform 0.01;

boundaryField
{
    inlet
    {
        type            fixedValue;
        value           uniform 0.01;
    }

    outlet
    {
        type            zeroGradient;
    }

    symmetry
    {
        type            symmetryPlane;
    }

    farfield
    {
        type            zeroGradient;
    }

    wing
    {
        type            kqRWallFunction;
        value           uniform 0.01;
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

internalField   uniform 10;

boundaryField
{
    inlet
    {
        type            fixedValue;
        value           uniform 10;
    }

    outlet
    {
        type            zeroGradient;
    }

    symmetry
    {
        type            symmetryPlane;
    }

    farfield
    {
        type            zeroGradient;
    }

    wing
    {
        type            omegaWallFunction;
        value           uniform 10;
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
        type            symmetryPlane;
    }

    farfield
    {
        type            calculated;
        value           uniform 0;
    }

    wing
    {
        type            nutkWallFunction;
        value           uniform 0;
    }
}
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

wing.stl
{
    extractionMethod    extractFromSurface;
    
    extractFromSurfaceCoeffs
    {
        includedAngle   150;
    }
    
    writeObj            yes;
}

farField.stl
{
    extractionMethod    extractFromSurface;
    
    extractFromSurfaceCoeffs
    {
        includedAngle   150;
    }
    
    writeObj            yes;
}
"""

    def __init__(self, case_dir, stl_path, far_field_stl_path=None):
        self.case_dir = case_dir
        self.stl_path = stl_path
        self.far_field_stl_path = far_field_stl_path

    def generate_case(self, aoa=0.0, velocity_mag=10.0, rho=1.225, nu=1.5e-05, mesh_settings=None, solver_settings=None, ref_area=0.3889, ref_length=0.4):
        """
        Creates the case directory and writes all necessary files.
        
        Args:
            aoa (float): Angle of attack in degrees.
            velocity_mag (float): Magnitude of velocity.
            mesh_settings (dict): Optional mesh params {'nx': 200, 'ny': 15, 'nz': 30, 'ref_min': 8, 'ref_max': 10}.
            solver_settings (dict): Optional solver params {'end_time': 3000}.
            ref_area (float): Reference area for force coefficients.
            ref_length (float): Reference length for force coefficients.
        """
        self.aoa = aoa
        self.velocity_mag = velocity_mag
        self.ref_area = ref_area
        self.ref_length = ref_length
        self.mesh_settings = mesh_settings or {'nx': 100, 'ny': 20, 'nz': 20, 'ref_min': 5, 'ref_max': 6}
        self.rho = rho
        self.nu = nu
        self.solver_settings = solver_settings or {'end_time': 3000}
        
        self._create_directory_structure()
        self._copy_geometry()
        self._write_0_folder(aoa, velocity_mag)
        self._write_constant_folder()
        self._write_system_folder()

    def _create_directory_structure(self):
        """Creates 0, constant, constant/triSurface, system, system/include."""
        # Only remove if it's not the current directory or a parent of our source
        # For simplicity, we just use os.makedirs which is safer
        # If the user wants a clean slate, they should handle it outside or we can clean subdirs
        
        folders = [
            os.path.join(self.case_dir, "0"),
            os.path.join(self.case_dir, "constant", "triSurface"),
            os.path.join(self.case_dir, "system")
        ]
        
        for folder in folders:
            os.makedirs(folder, exist_ok=True)

    def _copy_geometry(self):
        """Copies the STL files to constant/triSurface/."""
        dest_wing = os.path.join(self.case_dir, "constant", "triSurface", "wing.stl")
        
        # Skip if src and dst are the same
        if os.path.abspath(self.stl_path) == os.path.abspath(dest_wing):
            return
            
        shutil.copy(self.stl_path, dest_wing)

    def _write_0_folder(self, aoa, velocity_mag):
        """Writes initial conditions U, p, k, omega."""
        # Calculate velocity components
        # AoA positive -> flow comes from slightly below? 
        # Usually: U_x = V * cos(a), U_z = V * sin(a)
        # Check coordinate system in blockMeshDict. Vertices are Z=0..15, Y=-3.25..3.25.
        # This looks like Y is spanwise/thickness?
        # Wait, if blockMesh has Z from 0 to 15, and Y small, maybe Z is span?
        # Let's look at U file: internalField uniform (20 0 0).
        # Typically drag is X, lift is Y or Z.
        # If vertices are (0 -3.25 0) to (50 3.25 15), then X is 0..50 (streamwise).
        # Y is -3.25 .. 3.25 (vertical/thickness?).
        # Z is 0 .. 15 (spanwise?).
        # If it's a wing, usually AoA is rotation in X-Y plane (pitch).
        # If Z is span (0 to 15), then Y is the "up" direction for lift.
        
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
        # Calculate force directions based on AoA
        rad = math.radians(self.aoa)
        # Drag is parallel to flow: (cos(a) 0 sin(a))
        drag_dir = f"({math.cos(rad):.6f} 0.0 {math.sin(rad):.6f})"
        # Lift is perpendicular to flow: (-sin(a) 0 cos(a))
        lift_dir = f"({-math.sin(rad):.6f} 0.0 {math.cos(rad):.6f})"

        # Format templates with settings
        control_content = self.CONTROL_DICT_TEMPLATE.format(
            end_time=self.solver_settings['end_time'],
            velocity_mag=self.velocity_mag,
            l_ref=self.ref_length,
            a_ref=self.ref_area,
            lift_dir=lift_dir,
            drag_dir=drag_dir,
            rho=self.rho
        )
        
        block_content = self.BLOCK_MESH_DICT_TEMPLATE.format(
            nx=self.mesh_settings['nx'], 
            ny=self.mesh_settings['ny'], 
            nz=self.mesh_settings['nz']
        )
        
        snappy_content = self.SNAPPY_HEX_MESH_DICT_TEMPLATE.format(
            ref_min=self.mesh_settings['ref_min'],
            ref_max=self.mesh_settings['ref_max']
        )
        
        self._write_file("system/controlDict", control_content)
        self._write_file("system/fvSchemes", self.FV_SCHEMES_TEMPLATE)
        self._write_file("system/fvSolution", self.FV_SOLUTION_TEMPLATE)
        self._write_file("system/blockMeshDict", block_content)
        self._write_file("system/snappyHexMeshDict", snappy_content)
        self._write_file("system/surfaceFeatureExtractDict", self.SURFACE_FEATURE_EXTRACT_DICT_TEMPLATE)

    def _write_file(self, relative_path, content):
        path = os.path.join(self.case_dir, relative_path)
        # Ensure parent dir exists (just in case)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Aggressive overwrite: try to delete first
        if os.path.exists(path):
            try:
                os.remove(path)
                # print(f"DEBUG: Deleted existing {path} before overwrite")
            except Exception as e:
                print(f"Warning: Could not delete {path} before overwrite: {e}")
                
        with open(path, "w", newline='\n') as f:
            f.write(content)


def generate_case(case_dir, stl_file, velocity, alpha, rho, nu, 
                  reference_area, reference_length):
    """
    Top-level wrapper for CaseGenerator to match the integration signature.
    """
    generator = CaseGenerator(case_dir, stl_file)
    generator.generate_case(
        aoa=alpha,
        velocity_mag=velocity,
        rho=rho,
        nu=nu,
        ref_area=reference_area,
        ref_length=reference_length
    )
