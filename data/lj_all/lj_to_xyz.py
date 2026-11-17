from pathlib import Path


input_file_list=[x for x in list(Path.glob(Path('.'), '*')) if x.suffix not in ['.tar', '.xyz', '.py']]
input_file_list=[x for x in input_file_list if not str(x.name).endswith('i')]

print(input_file_list)

for file_path in input_file_list:
    start_line=file_path.name
    atom_lines = []
    with open(file_path, 'r') as f:
        file_contents = f.readlines()
    for i, line in enumerate(file_contents):
        atom_lines.append(f'C\t{line}')

    atom_lines = "".join(atom_lines)

    xyz_content=f"{start_line}\n\n{atom_lines}"
    Path('xyz').mkdir(exist_ok=True)
    with open(f"{Path('xyz', file_path.stem + '.xyz')}", 'w') as f:
        f.write(xyz_content)
