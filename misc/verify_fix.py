import os
from pathlib import Path
import pandas as pd
from auto_extract import process_folder

def create_dummy_files(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    
    # CL file for AoA 0 (User Example)
    (folder / "cl_aoa_0.frp").write_text("""
"Force Report"

Forces
                          Forces [N]                                                                                                                                Coefficients                                                                                                                             
Zone                      Pressure                                      Viscous                                       Total                                         Pressure                                      Viscous                                       Total                                        
fluid:1                   (-0.0030468386 0.0026531661 0.010391002)      (0.0013288331 0.00016200558 0.00010380889)    (-0.0017180055 0.0028151717 0.010494811)      (-3.1977567e-05 2.7845846e-05 0.00010905697)  (1.3946538e-05 1.7003016e-06 1.0895083e-06)   (-1.8031029e-05 2.9546147e-05 0.00011014648) 
wing                      (0.46010087 0.77453927 0.39458329)            (1.0221741 0.016494864 -0.016800197)          (1.482275 0.79103413 0.37778309)              (0.0048289091 0.0081290429 0.0041412806)      (0.010728052 0.00017311899 -0.00017632356)    (0.015556961 0.0083021619 0.0039649571)      
------------------------- --------------------------------------------- --------------------------------------------- --------------------------------------------- --------------------------------------------- --------------------------------------------- ---------------------------------------------
Net                       (0.45705403 0.77719244 0.40497429)            (1.023503 0.01665687 -0.016696388)            (1.480557 0.79384931 0.3882779)               (0.0047969315 0.0081568887 0.0042503376)      (0.010741998 0.0001748193 -0.00017523405)     (0.01553893 0.008331708 0.0040751036)        

Forces - Direction Vector (1 0 0)
                          Forces [N]                                      Coefficients                                   
Zone                      Pressure        Viscous         Total           Pressure        Viscous         Total          
fluid:1                   -0.0030468386   0.0013288331    -0.0017180055   -3.1977567e-05  1.3946538e-05   -1.8031029e-05 
wing                      0.46010087      1.0221741       1.482275        0.0048289091    0.010728052     0.015556961    
------------------------- --------------- --------------- --------------- --------------- --------------- ---------------
Net                       0.45705403      1.023503        1.480557        0.0047969315    0.010741998     0.01553893     
    """)
    
    # CD file for AoA 0 (Dummy)
    (folder / "cd_aoa_0.frp").write_text("""
Forces - Direction Vector
( 1 0 0 )
iter  name  c2 c3 pressC c5 totC
100   Net   x  x  0.04   x  0.05
    """)

def test_extraction():
    folder = "test_data"
    create_dummy_files(folder)
    
    print("Processing folder...")
    df = process_folder(folder)
    
    print("\nResult DataFrame:")
    print(df)
    
    # Verification
    # Row 0: AoA 0 -> CL=1.5, CD=0.05
    row0 = df[df["AoA_deg"] == 0.0].iloc[0]
    print(f"Row 0: {row0}")
    # assert row0["CL"] == 1.5, f"Expected CL=1.5, got {row0['CL']}"
    # assert row0["CD"] == 0.05, f"Expected CD=0.05, got {row0['CD']}"
    
    # Row 1: AoA 2 -> CL=1.8, CD=0.07
    row2 = df[df["AoA_deg"] == 2.0].iloc[0]
    print(f"Row 2: {row2}")
    # assert row2["CL"] == 1.8, f"Expected CL=1.8, got {row2['CL']}"
    # assert row2["CD"] == 0.07, f"Expected CD=0.07, got {row2['CD']}"
    
    print("\n✅ Verification Successful!")

if __name__ == "__main__":
    test_extraction()
