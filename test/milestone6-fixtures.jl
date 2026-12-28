import HKQM
using HKQM: UnitfulAtomic, @u_str, ustrip
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
using LinearAlgebra

const M6H = HKQM.HelmholtzKernel
const M6Q = HKQM.QuantumSystem

function m6_grid(storage=Array;T=Float64,metric=:exact,order=4)
    bounds = ((-3,-.4,3),(-2.5,2.5),(-2.75,.6,2.75))
    axes = map(bounds) do b
        M6H.ElementGridVectorLobatto(T,M6H.ElementVector((T.(b) .* u"bohr")...),order)
    end
    aux = AuxiliaryGrid(T,(0,.5,2,8,32),(5,5,5,5))
    return M6H.ElementGridArray(axes...;array_type=storage,tgrid=aux,
                            mass_matrix=metric,tail_correction=true)
end

function m6_transform(storage)
    source = reshape(ComplexF64.(1:24,range(-1,1;length=24)),2,3,4)
    x = reshape(ComplexF64.(1:6,1:6),2,3)'
    y = reshape(ComplexF64.(1:6),3,2)'
    z = reshape(ComplexF64.(1:12,12:-1:1),3,4)
    reference = [sum(x[i,a]*y[j,b]*z[k,c]*source[a,b,c]
                     for a in 1:2,b in 1:3,c in 1:4)
                 for i in 1:3,j in 1:2,k in 1:3]
    src = storage(source)
    factors = (adjoint(storage(parent(x))), transpose(storage(parent(y))),
               storage(z))
    out = similar(src,3,2,3)
    scratch = (similar(src,2,3,3),similar(src,2,2,3))
    M6H.contract_add!(out,src,factors,scratch,true,false)
    M6H.contract_add!(out,src,factors,scratch,0.5,true)
    @test Array(out) ≈ 1.5 .* reference
end

