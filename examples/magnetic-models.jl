import HKQM
using HKQM: @u_str, UnitfulAtomic, ustrip
using HKQM.HelmholtzKernel, HKQM.QuantumSystem

function magnetic_model_grid(;radius=5,order=6,metric=:exact,T=Float64,storage=Array,
                             fractions=(-1,0,1))
    edges = map(x -> T(radius*x)*u"bohr",fractions)
    axis = ElementGridVectorLobatto(T,ElementVector(edges...),order)
    aux = AuxiliaryGrid(T,(0,.5,2,8,32),(8,8,8,8))
    return ElementGridArray(axis,axis,axis;array_type=storage,tgrid=aux,
                           mass_matrix=metric,tail_correction=true)
end

function harmonic_model(grid,ω=(1.,1.,1.);offset=5.)
    s = HKQM.QuantumSystem.coulomb_scale(grid,eltype(grid.weights))
    V(x,y,z) = sum(abs2,ω .* (x,y,z) ./ s)/2-offset
    h = HamiltonOperator(LocalPotential(V))
    seed = gaussian_orbitals(grid,(CartesianGaussian((0,0,0),.5),))
    return h,seed
end

function gaussian_well(grid;centers=((0,0,0),),depth=7,exponents=(.25,.35,.4))
    T = eltype(grid.weights)
    scale = HKQM.QuantumSystem.coulomb_scale(grid,T)
    function V(x,y,z)
        r = (x,y,z) ./ scale
        return -T(depth)*sum(c -> exp(-sum(T.(exponents) .* abs2.(r .- c))),centers)
    end
    return HamiltonOperator(LocalPotential(V))
end

function ring_model(grid,number;radius=2.2,aspect=number == 4 ? .8 : 1.)
    number in (4,6) || throw(ArgumentError("ring must have four or six wells"))
    angles = 2π .* (0:number-1) ./ number .+ (number == 4 ? π/4 : 0)
    centers = [(radius*cos(θ),aspect*radius*sin(θ),0.) for θ in angles]
    h = gaussian_well(grid;centers,depth=5,exponents=(.65,.65,.85))
    # Totally symmetric combination and the lowest angular harmonics.
    weights = number == 4 ? (ones(number), cos.(angles)) :
        (ones(number),cos.(angles),sin.(angles))
    seeds = gaussian_orbitals(grid,Tuple([CartesianGaussian(c,.75;coefficient=a)
                                          for (c,a) in zip(centers,col)] for col in weights))
    return (; h,seeds,centers)
end
