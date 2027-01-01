# Milestone 5 measurement data

Run from the repository root with Julia 1.13.5. The checked runs used two
Julia threads and one BLAS thread on x86-64 (Julia CPU target znver5).
Run IDs persist when resuming an existing file. Use a fresh destination
for independent replicates.

```sh
for setup in core refinement options extended; do
    OPENBLAS_NUM_THREADS=1 julia --project -t2 benchmark/milestone5.jl "$setup" /tmp/m5-runs.toml
done
OPENBLAS_NUM_THREADS=1 julia --project -t2 benchmark/milestone5-xc.jl /tmp/m5-xc-default.toml
python3 benchmark/milestone5-summary.py
```

The runs.toml file stores each attempt under [[run]], with the exact geometry
and grid, smoothing, projection, auxiliary Poisson/Helmholtz rule, Gaussian
terms, XC method, SCF controls, convergence, energies and density probes.
Times are wall-clock observations that include first-use compilation.
The direct comparison reports signed and absolute deltas for converged runs
against the largest available Psi4 basis in the reference records.
It leaves missing comparable values empty. TOML omits optional measurements,
including unscaled HF exchange when the semilocal solver skips it. A zero
scaled exchange is recorded explicitly. JSON reference rows use null for
missing entries.

## Psi4 benchmarks

The measured environment used Python 3.12 and these Conda-forge packages.

- psi4 1.11 py312h39b40a1_4
- libxc-c 7.2.1 cpu_hed2233d_0

The geometries come from [Milestone 4 systems.toml](../milestone4-results/systems.toml).
Use a scratch working directory for Psi4's process timer.

```sh
micromamba create -n hkqm-psi4 -c conda-forge psi4=1.11 python=3.12 libxc-c=7.2.1
repo=$(pwd)
scratch=$(mktemp -d)
driver="$repo/benchmark/milestone4-psi4.py"
(cd "$scratch" && micromamba run -n hkqm-psi4 python "$driver" --systems He H2 \
    --method lda pbe pbe0 b3lyp kt2 --basis cc-pVTZ cc-pVQZ cc-pV5Z --output /tmp/psi4.jsonl)
(cd "$scratch" && micromamba run -n hkqm-psi4 python "$driver" --systems He H2 \
    --method pbe pbe0 --basis cc-pV5Z --xc-radial 175 --xc-angular 974 \
    --output /tmp/psi4-grid.jsonl)
(cd "$scratch" && micromamba run -n hkqm-psi4 python "$driver" --systems Li+ Be HeH+ Ne H2O \
    --method pbe pbe0 --basis cc-pVTZ cc-pVQZ --output /tmp/psi4-extended.jsonl)
```

## Verification with Libxc third derivatives

The xc-default.toml file uses Libxc 7.0.0 from Libxc_jll 7.0.0+2. Its
advertised derivative orders end at two. The xc-kxc.toml file uses the CPU
library from the Conda-forge 7.2.1 environment above. Both use Libxc.jl 0.3.27
and all Libxc calls use FP64. On the tested Linux x86-64 platform the two C
libraries share SONAME 15. Use an isolated artifact override to verify the
higher derivative paths without changing the project's dependencies. Set
psi4_prefix to the independent environment's installation directory.

```sh
jll_lib=$(julia --project -e 'import Libxc; print(dirname(realpath(Libxc.libxc)))')
verify_depot=$(mktemp -d)
replacement=$(mktemp -d)
mkdir -p "$verify_depot/artifacts" "$replacement/lib"
ln -s "$psi4_prefix/lib/libxc.so" "$replacement/lib/libxc.so"
ln -s "$jll_lib/libxcf03.so" "$replacement/lib/libxcf03.so"
cat > "$verify_depot/artifacts/Overrides.toml" <<EOF_OVERRIDE
[a56a6d9d-ad03-58af-ab61-878bf78270d6]
Libxc = "$replacement"
EOF_OVERRIDE
export JULIA_DEPOT_PATH="$verify_depot:${JULIA_DEPOT_PATH:-$HOME/.julia}:"
OPENBLAS_NUM_THREADS=1 julia --project -t2 -e 'using Test; include("test/test-milestone5.jl")'
OPENBLAS_NUM_THREADS=1 julia --project -t2 benchmark/milestone5-xc.jl /tmp/m5-xc-kxc.toml
```

The data show the maximum meaningful derivative order in each backend,
fixed-state energy/operator errors, a finite-difference step sweep, and
low-density and zero-gradient values. The reported errors concern the
semilocal fixed-state derivatives. Total-energy reference differences are
for different nuclear Hamiltonians. See the [milestone report](../../development/reports/milestone5-results.md).
