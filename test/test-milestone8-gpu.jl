using Test
import HKQM
using HKQM: UnitfulAtomic, @u_str
using HKQM.HelmholtzKernel, HKQM.QuantumSystem
isdefined(@__MODULE__,:m6_storage) || include("milestone6-device.jl")

@testset "Milestone 8 device transfers and explicit XC mode" begin
    for mass_matrix in (:exact,:lumped)
        cpu = ElementGridSymmetricBox(Float32,6u"bohr";nelements=1,npoints=3,mass_matrix,
                                      tgrid=AuxiliaryGrid(Float32,(0,.5,2,8,32),4))
        gpu = ElementGridArray(cpu;array_type=m6_storage)
        back = ElementGridArray(gpu;array_type=Array)
        @test back.r == cpu.r && back.mass_matrix === mass_matrix
        @test back.Ttensor[1].Tmat == cpu.Ttensor[1].Tmat
        @test back.exact_mass[1] == cpu.exact_mass[1]
        psi = QuantumState(cpu,(x,y,z)->complex(exp(-(x*x+y*y+z*z)),.01f0*x))
        trial = QuantumState(gpu,psi)
        @test get_values(QuantumState(back,trial)) == get_values(psi)
        @test braket(trial,trial) ≈ braket(psi,psi)
        rho = ScalarField(cpu,real.(get_values(psi));unit=u"bohr^-3")
        @test get_values(ScalarField(back,ScalarField(gpu,rho))) == get_values(rho)
        j = CurrentField(cpu,(get_values(rho),get_values(rho),get_values(rho));metadata=(;direction=(0,0,1)))
        moved = CurrentField(gpu,j)
        @test CurrentField(back,moved).components == j.components
        @test moved.metadata == j.metadata && moved.scale == j.scale
        src = get_values(trial)
        out = similar(src)
        ws = GreenWorkspace(gpu,src)
        apply_poisson!(out,gpu,src;workspace=ws)
        @test Array(out) ≈ apply_poisson(cpu,get_values(psi))
        helmholtz_load!(out,gpu,src,.3f0;workspace=ws)
        @test Array(project_load!(out,gpu)) ≈ apply_helmholtz(cpu,get_values(psi),.3f0)
        h = HamiltonOperator(LocalPotential((x,y,z)->-5f0*exp(-(x*x+y*y+z*z))))
        controls = (;maxiter=0,verbosity=0)
        @test_throws ArgumentError dft(h,trial;functional=:lda,controls...)
        xc_cpu,xc_gpu = m6_functionals(:lda)
        try
            options = "--staged-xc" in ARGS ? (;functional=xc_gpu) :
                      (;functional=:lda,xc_library=xc_gpu.library)
            result = dft(h,trial;options...,controls...)
            host = dft(h,psi;functional=xc_cpu,controls...)
            @test result.functional.mode === ("--staged-xc" in ARGS ? :staged : :native)
            @test electronic_energy(result) ≈ electronic_energy(host) rtol=3e-5
            @test get_values(only(get_states(result,back))) == Array(get_values(only(get_states(result))))
        finally
            close(xc_cpu)
            close(xc_gpu)
        end
    end
end
