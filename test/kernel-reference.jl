using QuadGK

# Evaluate the Lagrange cardinal polynomial directly in local coordinates.
function reference_basis(element, i)
    nodes = BigFloat.(element.basis.nodes)
    a,b = BigFloat.(ustrip.(element_bounds(element)))
    other = nodes[setdiff(eachindex(nodes),[i])]
    denominator = prod((nodes[i]-node for node in other); init=one(BigFloat))
    return x -> begin
        ξ = 2(x-a)/(b-a)-1
        prod((ξ-node for node in other); init=one(ξ))/denominator
    end
end

# At large t, z=t(y-x) resolves the narrow ridge without using kernel
# moments. The omitted |z|>12 Gaussian tails are below 1e-62 in the integral.
function reference_entry(x,y,t,i,j; rtol=big"1e-15")
    return setprecision(BigFloat,192) do
        a,b = BigFloat.(ustrip.(element_bounds(x)))
        c,d = BigFloat.(ustrip.(element_bounds(y)))
        lx,ly = reference_basis(x,i), reference_basis(y,j)
        τ = BigFloat(t)
        if τ*(max(b,d)-min(a,c)) <= 2
            integrand(s) = lx(s)*quadgk(v -> ly(v)*exp(-abs2(τ*(s-v))),c,d;rtol,atol=rtol/1000,order=15)[1]
            return quadgk(integrand,a,b;rtol,atol=rtol/1000,order=15)[1]
        end
        knots = BigFloat[-12,-6,-3,0,3,6,12]
        outer = sort!(unique!([a; filter(s -> a < s < b,
                             [v-z/τ for v in (c,d) for z in knots]); b]))
        function ridge(s)
            low,high = max(-12,τ*(c-s)), min(12,τ*(d-s))
            low >= high && return zero(s)
            inner = [low; filter(z -> low < z < high,knots); high]
            return lx(s)*quadgk(z -> ly(s+z/τ)*exp(-z*z),inner...;rtol,atol=rtol/1000,order=15)[1]/τ
        end
        return quadgk(ridge,outer...;rtol,atol=rtol/1000,order=15)[1]
    end
end
