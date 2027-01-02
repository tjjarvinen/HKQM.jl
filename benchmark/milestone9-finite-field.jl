include("../development/examples/magnetic-ring-m9.jl")

function finite_ring_flux(grid, h, reference, field)
    magnetic = MagneticHamiltonian(h,grid;magnetic_field=(0,0,field))
    result = rhf(magnetic,6;grid,initial_states=reference,shift=-4.5,damping=.45,
        residual_tol=2e-9,energy_tol=nothing,subspace_tol=nothing,verbosity=0,maxiter=300)
    println((; field,result.status,result.iterations,residual=result.diagnostics.residual))
    isconverged(result) || error("finite-field RHF terminated with $(result.status)")
    j = current_density(magnetic,result)
    return current_flux(j;axis=:y,position=0u"bohr",
        ranges=((0u"bohr",6u"bohr"),(-6u"bohr",6u"bohr")))
end

if abspath(PROGRAM_FILE) == @__FILE__
    (;grid,ref) = magnetic_ring(;method=:rhf,nelements=4,npoints=7,iterations=0)
    isconverged(ref) || error("field-free RHF terminated with $(ref.status)")
    (;h) = ring_model(grid,6;make_seeds=false)
    step = 1e-4
    low = finite_ring_flux(grid,h,ref,-step)
    high = finite_ring_flux(grid,h,ref,step)
    println((; low,high,step,derivative=uconvert(u"nA/T",(high-low)/(2step*ATOMIC_MAGNETIC_FIELD))))
end
