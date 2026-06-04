import urllib.request

url = "https://raw.githubusercontent.com/JuliaFEM/FEMPlates.jl/master/src/dkt.jl"
try:
    with urllib.request.urlopen(url) as response:
        content = response.read().decode('utf-8')
    with open("scratch/dkt.jl", "w", encoding="utf-8") as f:
        f.write(content)
    print("Successfully fetched dkt.jl. Total lines:", len(content.splitlines()))
except Exception as e:
    print("Error fetching dkt.jl:", e)
