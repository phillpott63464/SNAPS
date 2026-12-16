# SHIFTX2 with Podman

Build the image from this directory:

```sh
podman build -t shiftx2:1.13 -f Containerfile .
```

The build downloads the SHIFTX2 v1.13 Linux archive from shiftx2.ca and verifies its SHA-256 checksum. It targets x86-64 Linux and includes 32-bit libraries for the bundled BLAST executable. The program itself prints a 1.10A version banner even though the downloaded archive is named v1.13.

Run a prediction on a PDB file in the current directory:

```sh
podman run --rm --userns=keep-id -v "$PWD:/work:Z" shiftx2:1.13 \
  -i /work/input.pdb -o /work/prediction.csv
```

Replace `input.pdb` with your filename. The output is written to the mounted directory. SHIFTX2 also creates temporary files alongside the input, so the directory must be writable. On systems without SELinux, the `:Z` mount option can be omitted.

For the program's other options, run `podman run --rm shiftx2:1.13 --help`. SHIFTX2 can report errors while exiting successfully; check its output and confirm that the prediction file was generated.

For single-file predictions, use the wrapper (it builds the image if missing):

```sh
./shiftx2.sh /path/to/stem.pdb > stem.cs
```

To use the short command in your shell:

```sh
export PATH="/home/michiko/apps/shiftx2:$PATH"
shiftx2 stem.pdb > stem.cs
```

The wrapper writes predictions to stdout and build/progress messages to stderr. Redirect stdout to save a `.cs` file. It accepts exactly one file and supports paths containing spaces.

The BMRB pipeline calls `shiftx2.sh` with `SHIFTX2_ALLOW_SHIFTX_PLUS=1`. If SHIFTY+ fails and SHIFTX2 reports that it produced a structure-only SHIFTX+ prediction, the wrapper emits the CSV and logs the fallback on stderr.
