using AtomsBase, HKQM.HelmholtzKernel, HKQM.QuantumSystem, Unitful, UnitfulAtomic

axis = ElementGridVectorLobatto(ElementVector(([-8.,-3.,-1.,0.,1.,3.,8.] .* u"bohr")...), 5)
grid = ElementGridArray(axis,axis,axis;mass_matrix=:exact,tail_correction=true)
origin = (0.,0.,0.)
hydrogen = isolated_system([Atom(:H,collect(origin).*u"bohr")])
seed = gaussian_orbitals(grid,(CartesianGaussian(origin,.5),))
controls = (;verbosity=0,damping=.7,residual_tol=2e-5,energy_tol=nothing,overlap_tol=nothing)

one = electronic_structure(hydrogen;grid,charge=0,nuclear_potential=Gygi(a=2.),
                           initial_orbitals=seed,shift=-.7,controls...)
@show one.solver.status one.electronic_energy one.total_energy

centers = ((0.,0.,-.7),(0.,0.,.7))
molecule = isolated_system([Atom(:H,collect(r).*u"bohr") for r in centers])
axis = ElementGridVectorLobatto(ElementVector(([-7.,-3.,-1.,0.,1.,3.,7.] .* u"bohr")...), 5)
grid = ElementGridArray(axis,axis,axis;mass_matrix=:exact,tail_correction=true)
bonding = gaussian_orbitals(grid,(map(r -> CartesianGaussian(r,.5),centers),))
attraction = NuclearPotential(molecule,Harrison(c=.4u"bohr"))
two = rhf(molecule;grid,charge=0,nuclear_potential=attraction,initial_orbitals=bonding,
          shift=-.8,local_options=(;quadrature=8),controls...)
@show two.solver.status two.electronic_energy two.nuclear_repulsion two.total_energy
