import sys
import os
import numpy as np
from collections import defaultdict

def parse_stl_ascii(filepath):
    triangles = []
    with open(filepath, 'r') as f:
        lines = f.readlines()
        
    current_tri = []
    for line in lines:
        line = line.strip().lower()
        if line.startswith('vertex'):
            parts = line.split()
            coords = tuple(map(float, parts[1:]))
            current_tri.append(coords)
        elif line.startswith('endloop'):
            if len(current_tri) == 3:
                triangles.append(tuple(current_tri))
            current_tri = []
    return triangles

def analyze_stl(triangles):
    print(f"Total Triangles: {len(triangles)}")
    
    # 1. Edge connectivity
    # Canonical edge: sorted tuple of two vertices
    edge_map = defaultdict(list)
    
    for i, tri in enumerate(triangles):
        edges = [
            tuple(sorted((tri[0], tri[1]))),
            tuple(sorted((tri[1], tri[2]))),
            tuple(sorted((tri[2], tri[0])))
        ]
        for e in edges:
            edge_map[e].append(i)
            
    # Check for open edges (only 1 triangle) and non-manifold edges (> 2 triangles)
    open_edges = [e for e, tris in edge_map.items() if len(tris) == 1]
    multi_edges = [e for e, tris in edge_map.items() if len(tris) > 2]
    
    print(f"Total Edges: {len(edge_map)}")
    print(f"Open Edges (Holes): {len(open_edges)}")
    print(f"Non-Manifold Edges (>2 tris): {len(multi_edges)}")
    
    if open_edges:
        print("\nFirst 5 Open Edges:")
        for e in open_edges[:5]:
            print(f"  {e}")
            
    # 2. Degenerate triangles (zero area)
    degenerate = 0
    for tri in triangles:
        p1, p2, p3 = map(np.array, tri)
        area = 0.5 * np.linalg.norm(np.cross(p2-p1, p3-p1))
        if area < 1e-12:
            degenerate += 1
    print(f"Degenerate Triangles (Area ~ 0): {degenerate}")

    # 3. Component counting (Connectivity)
    # Simple BFS to find connected components
    visited = set()
    components = 0
    
    tri_to_edges = []
    for tri in triangles:
        tri_to_edges.append([
            tuple(sorted((tri[0], tri[1]))),
            tuple(sorted((tri[1], tri[2]))),
            tuple(sorted((tri[2], tri[0])))
        ])
    
    for i in range(len(triangles)):
        if i not in visited:
            components += 1
            queue = [i]
            visited.add(i)
            while queue:
                curr = queue.pop(0)
                # Find neighbors via shared edges
                for edge in tri_to_edges[curr]:
                    for neighbor in edge_map[edge]:
                        if neighbor not in visited:
                            visited.add(neighbor)
                            queue.append(neighbor)
                            
    print(f"Connected Components (Islands): {components}")

    # 4. Bounding Box
    all_pts = np.array(triangles).reshape(-1, 3)
    p_min = np.min(all_pts, axis=0)
    p_max = np.max(all_pts, axis=0)
    print(f"Bounding Box: {p_min} to {p_max}")
    print(f"Dimensions: {p_max - p_min}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python check_stl.py <path_to_stl>")
        sys.exit(1)
    
    path = sys.argv[1]
    if not os.path.exists(path):
        print(f"File not found: {path}")
        sys.exit(1)
        
    tris = parse_stl_ascii(path)
    if not tris:
        print("Empty or invalid STL file.")
    else:
        analyze_stl(tris)
