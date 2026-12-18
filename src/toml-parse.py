import tomllib

with open('models/example.toml', 'rb') as f:
    data = tomllib.load(f)

print(f"name: '{data['model']['name']}'   version: '{data['model']['version']}'")
print({data['dimensions']})
print(f"cnt layers: {len(data['layers'])}\n")

for i in data['layers']:
    print(i)
