system1 = GetSystem(Name="SYS")
model1 = system1.GetContainer(ComponentName="Model")
mesh1 = model1.GetMesh()
solution1 = model1.GetSolution()

# Update geometry (if needed)
model1.Refresh()

# Mesh step
mesh1.ElementSize = Quantity("5 [mm]")
mesh1.GenerateMesh()
mesh1.ExportMesh(FilePath="C:\\temp\\auto_mesh.cdb", Format=MeshExportFormat.CDB)

# Solve step
solution1.Solve(True)

# Optionally export results
solution1.ExportToTextFile(FilePath="C:\\temp\\results.txt")