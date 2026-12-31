const kB = Int64(10)^3
const MB = Int64(10)^6
const GB = Int64(10)^9
const TB = Int64(10)^12
const KiB = Int64(2)^10
const MiB = Int64(2)^20
const GiB = Int64(2)^30
const TiB = Int64(2)^40

workspace_limit(::Nothing) = nothing
function workspace_limit(value)
    value isa Real && !(value isa Bool) && isfinite(value) && 0 < value <= typemax(Int64) ||
        throw(ArgumentError("memory limit must be a finite byte count greater than zero and at most $(typemax(Int64))"))
    try
        return floor(Int64,value)
    catch e
        e isa InexactError || rethrow()
        throw(ArgumentError("memory limit exceeds the representable byte count"))
    end
end
