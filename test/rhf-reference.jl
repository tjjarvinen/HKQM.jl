using FastGaussQuadrature: gausslegendre

# Small independent reference. Lagrange values and derivatives are evaluated
# from their defining products. Assemble in native bohr units. Only the raw
# separable Coulomb kernel factors and quadrature data are shared with HKQM.
function rhf_reference(grid,potential)
    q,w = gausslegendre(5)
    rules = map(Tuple(grid.elements)) do axis
        start = 1
        map(axis.elements) do element
            x = collect(element)
            a,b = extrema(x)
            nodes = (b+a)/2 .+ (b-a)/2 .* q
            indices = start:start+length(x)-1
            start += length(x)-1
            others(i) = filter(!=(i),eachindex(x))
            denominator = [prod(x[i]-x[j] for j in others(i)) for i in eachindex(x)]
            values = [prod(t-x[j] for j in others(i))/denominator[i]
                      for t in nodes, i in eachindex(x)]
            derivatives = [sum(prod(t-x[k] for k in others(i) if k != j;init=1.0)
                               for j in others(i))/denominator[i]
                           for t in nodes, i in eachindex(x)]
            (; indices,nodes,w=w.*((b-a)/2),values,derivatives)
        end
    end
    dim = length(grid)
    mass_axes,stiffness = Vector{Matrix{Float64}}(),Vector{Matrix{Float64}}()
    for (axis,blocks) in zip(grid.elements,rules)
        mass = zeros(length(axis),length(axis))
        stiffness_axis = copy(mass)
        for r in blocks
            mass[r.indices,r.indices] .+= r.values'*Diagonal(r.w)*r.values
            stiffness_axis[r.indices,r.indices] .+= r.derivatives'*Diagonal(r.w)*r.derivatives
        end
        push!(mass_axes,mass)
        push!(stiffness,stiffness_axis)
    end
    lumped = grid.mass_matrix === :lumped
    exact_mass = kron(reverse(mass_axes)...)
    mx,my,mz = lumped ? map(m -> Diagonal(vec(sum(m;dims=1))),mass_axes) : mass_axes
    sx,sy,sz = stiffness
    mass = kron(mz,my,mx)
    kinetic = (kron(mz,my,sx)+kron(mz,sy,mx)+kron(sz,my,mx))/2
    indices = LinearIndices(size(grid))
    elements = map(collect(Iterators.product(rules...))) do (x,y,z)
        inds = vec(indices[x.indices,y.indices,z.indices])
        Q = kron(z.values,y.values,x.values)
        weights = kron(z.w,y.w,x.w)
        v = vec([potential(a,b,c) for a in x.nodes,b in y.nodes,c in z.nodes])
        (; inds,Q,weights,v)
    end
    ext = if lumped
        mass*Diagonal(vec(map(r -> potential(r...),grid)))
    else
        load = zeros(dim,dim)
        for (; inds,Q,weights,v) in elements
            load[inds,inds] .+= Q'*Diagonal(weights.*v)*Q
        end
        load
    end
    X,Y,Z = grid.Ttensor
    green = sum(eachindex(X.weights)) do i
        (2/sqrt(pi)*X.weights[i]) .* kron(Z.Tmat[:,:,i],Y.Tmat[:,:,i],X.Tmat[:,:,i])
    end
    if grid.tail_correction
        green .+= (pi/last(grid.auxiliary_bounds)^2) .* exact_mass
    end
    factor = cholesky(Symmetric(Matrix(mass)))
    function product(u,v)
        lumped && return u.*v
        load = zeros(promote_type(eltype(u),eltype(v)),dim)
        for (; inds,Q,weights) in elements
            load[inds] .+= Q'*(weights.*(Q*u[inds]).*(Q*v[inds]))
        end
        return factor\load
    end
    function multiplier(u)
        lumped && return Diagonal(u)
        load = zeros(eltype(u),dim,dim)
        for (; inds,Q,weights) in elements
            load[inds,inds] .+= Q'*Diagonal(weights.*(Q*u[inds]))*Q
        end
        return factor\load
    end
    return (; mass,kinetic,ext,h=factor\(kinetic+ext),C=factor\green,product,multiplier)
end

function reference_fock(ref,occupied)
    d = sum(ref.product(conj(s),s) for s in eachcol(occupied))
    j = ref.C*d
    K = sum(eachcol(occupied)) do s
        D = ref.multiplier(conj(s))
        ref.multiplier(s)*ref.C*D
    end
    F = ref.h+2ref.multiplier(j)-K
    energy = sum(eachcol(occupied)) do s
        dot(s,(ref.kinetic+ref.ext)*s)+dot(s,ref.mass*(F*s))
    end
    return F,energy
end

function reference_scf(ref,occupied;maxiter=100,tol=1e-10)
    for iteration in 0:maxiter
        F,energy = reference_fock(ref,occupied)
        action = F*occupied
        residual = action-occupied*(occupied'*ref.mass*action)
        r = sqrt(real(sum(conj.(residual).*(ref.mass*residual))))
        r <= tol && return (; occupied,energy=real(energy),iteration,residual=r)
        spectrum = eigen(Hermitian(ref.mass*F),Hermitian(Matrix(ref.mass)))
        occupied = spectrum.vectors[:,1:size(occupied,2)]
    end
    error("small dense RHF reference did not converge")
end
