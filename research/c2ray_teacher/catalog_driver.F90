! Standalone history for the locked H+He solver. The upstream test main imposes
! a uniform medium and its own clock. This main supplies an indexed physical
! density grid and snapshot times, leaving catalogue ingestion to sourceprops.
program c2ray_catalog
  use iso_fortran_env, only: int32, int64, error_unit
  use ieee_arithmetic, only: ieee_is_finite
  use precision, only: dp
  use my_mpi, only: mpi_setup, mpi_end, rank
#ifdef MPI
  use my_mpi, only: MPI_COMM_NEW, MPI_INTEGER
#endif
  use clocks, only: setup_clocks
  use sizes, only: mesh
  use file_admin, only: logf, timefile
  use nbody, only: dir_src
  use grid, only: dr, vol, sim_volume, x, y, z
  use cosmology_parameters, only: H0, Omega0
  use cosmology, only: Hz, zred, zred_t0, t0
  use material, only: ndens, xh, xhe, temperature_grid, temper_val, isothermal, clumping, set_clumping
  use cgsconstants, only: ini_rec_colion_factors
  use sed_parameters, only: T_eff_nominal
  use radiation_sed_parameters, only: S_star
  use radiation_tables, only: rad_ini, bb_photo_thick_table, bb_FreqBnd_UpperLimit
  use radiative_cooling, only: setup_cool
  use sourceprops, only: source_properties, NumSrc, srcpos, NormFlux, SrcSeries
  use evolve_data, only: evolve_ini, phih_grid, phihe_grid, phiheat, xh_av, xhe_av, xh_intermed, xhe_intermed
  use evolve, only: evolve3D
  use photonstatistics, only: initialize_photonstatistics, total_ion, totrec, totcollisions, recomions, &
       photon_loss, LLS_loss, dh0, dhe0, dhe2
  implicit none
  character(len=4096) :: folder, output_path
  character(len=3) :: suffix
  integer :: history, states, sources, ios, n, nsteps, nsrc, step
  integer(int64) :: log_offset = 1
  real(dp) :: start(6), dt, zmid, box_cm, zend, previous_z, elapsed, comoving_length
  real(dp), allocatable :: comoving_gas(:,:,:)

  call setup_clocks()
  call mpi_setup()
  if (command_argument_count() /= 2) call fail('Expected catalogue directory and output file')
  call get_command_argument(1, folder, status=ios)
  if (ios /= 0 .or. len_trim(folder) == 0 .or. len_trim(folder)+6 > len(dir_src)) call fail('Bad catalogue directory')
  call get_command_argument(2, output_path, status=ios)
  if (ios /= 0 .or. len_trim(output_path) == 0) call fail('Bad output path')
  open(newunit=history, file=trim(folder)//'/history.dat', status='old', action='read', iostat=ios)
  if (ios /= 0) call fail('Cannot open catalogue history')
  read(history, *, iostat=ios) n, nsteps, nsrc
  if (ios /= 0) call fail('Invalid catalogue header')
  if (n < 16 .or. any(mesh /= n) .or. nsteps < 1 .or. nsteps > 999) call fail('Invalid catalogue geometry or step count')
  if (nsrc < 1 .or. nsrc > product(mesh)) call fail('Bad source count')
  read(history, *, iostat=ios) start
  if (ios /= 0) call fail('Missing initial gas state')
  if (any(.not. ieee_is_finite(start)) .or. any(start <= 0.0_dp)) call fail('Invalid initial gas state')
  if (start(4) >= 1.0_dp .or. sum(start(5:6)) >= 1.0_dp) call fail('Invalid initial ion fractions')
  if (T_eff_nominal /= 50000.0_dp) call fail('Unexpected upstream blackbody temperature')

  isothermal = .false.
  temper_val = start(3)
  previous_z = start(1)
  zred_t0 = previous_z
  t0 = 0.0_dp
  elapsed = 0.0_dp
  comoving_length = start(2) * (1.0_dp + previous_z)
  allocate(x(n), y(n), z(n), ndens(n,n,n), comoving_gas(n,n,n))
  allocate(xh(n,n,n,0:1), xhe(n,n,n,0:2), temperature_grid(n,n,n,0:2))
  xh(:,:,:,1) = start(4)
  xh(:,:,:,0) = 1.0_dp - start(4)
  xhe(:,:,:,1) = start(5)
  xhe(:,:,:,2) = start(6)
  xhe(:,:,:,0) = 1.0_dp - start(5) - start(6)
  temperature_grid = real(temper_val, kind(temperature_grid))
  call set_grid(previous_z, start(2))
  call read_gas('000')
  comoving_gas = ndens / (1.0_dp + previous_z)**3
  call ini_rec_colion_factors(temper_val)
  if (rank == 0) then
    open(unit=timefile, file='results/timing.txt', status='new', action='write')
    open(unit=90, file='results/native_photon_statistics.txt', status='new', action='write')
    open(newunit=sources, file='results/sources_read.dat', status='new', action='write')
    open(newunit=states, file=trim(output_path), status='new', access='stream', form='unformatted', &
         action='write', convert='little_endian', iostat=ios)
    if (ios /= 0) call fail('Cannot create output file')
    write(states) 'C2RTOUT1', int([n, nsteps, 13, 14], int32)
  end if
  call rad_ini()
  if (.not. ieee_is_finite(S_star) .or. S_star <= 0.0_dp) call fail('Invalid native source normalization')
  call setup_cool()
  call initialize_photonstatistics()
  if (rank == 0) call record_spectrum()

  do step = 1, nsteps
    write(suffix, '(I3.3)') step
    read(history, *, iostat=ios) dt, zmid, box_cm, zend
    if (ios /= 0) call fail('Incomplete time history')
    if (any(.not. ieee_is_finite([dt, zmid, box_cm, zend])) .or. dt <= 0.0_dp .or. &
        zend < 0.0_dp .or. zmid >= previous_z .or. zmid <= zend) call fail('Invalid time interval')
    call set_grid(zmid, box_cm)
    call read_gas(suffix)
    if (any(abs(ndens / (1.0_dp + zmid)**3 / comoving_gas - 1.0_dp) > 2.e-12_dp)) &
         call fail('Frozen gas contrast changed')
    dir_src = trim(folder)//'/s'//suffix//'/'
    call source_properties(zred, step, dt, 0)
    call check_sources()
    if (step == 1) call evolve_ini()
    call evolve3D(elapsed, dt, 0)
    call verify_convergence()
    call check_fields()
    previous_z = zend
    elapsed = elapsed + dt
    if (rank == 0) call export_state()
  end do
  call finish_input(history)
  if (rank == 0) then
    close(states)
    close(sources)
    close(timefile)
    close(90)
  end if
  call mpi_end()

contains
  subroutine finish_input(unit)
    integer, intent(in) :: unit
    integer :: status
    character(len=1) :: extra
    read(unit, '(A)', iostat=status) extra
    if (.not. is_iostat_end(status)) call fail('Unexpected records or input error')
    close(unit)
  end subroutine finish_input

  subroutine set_grid(redshift, length_cm)
    real(dp), intent(in) :: redshift, length_cm
    integer :: i
    if (abs(length_cm * (1.0_dp + redshift) / comoving_length - 1.0_dp) > 2.e-12_dp) &
         call fail('Inconsistent comoving length')
    zred = redshift
    Hz = H0 * sqrt(Omega0) * (1.0_dp + zred)**1.5_dp
    sim_volume = length_cm**3
    dr = length_cm / real(mesh, dp)
    vol = product(dr)
    do i = 1, n
      x(i) = (i - 0.5_dp) * dr(1)
      y(i) = (i - 0.5_dp) * dr(2)
      z(i) = (i - 0.5_dp) * dr(3)
    end do
    call set_clumping(zred)
    if (clumping /= 1.0) call fail('Unexpected native clumping')
  end subroutine set_grid

  subroutine read_gas(index_text)
    character(len=*), intent(in) :: index_text
    integer :: gas, status, row, i, j, k
    real(dp) :: density
    open(newunit=gas, file=trim(folder)//'/gas'//index_text//'.dat', status='old', action='read', iostat=status)
    if (status /= 0) call fail('Cannot open indexed gas table')
    ndens = 0.0_dp
    do row = 1, product(mesh)
      read(gas, *, iostat=status) i, j, k, density
      if (status /= 0) call fail('Truncated gas table')
      if (min(i,j,k) < 1 .or. max(i,j,k) > n) call fail('Gas coordinate outside box')
      if (.not. ieee_is_finite(density) .or. density <= 0.0_dp) call fail('Invalid proper nuclei density')
      if (ndens(i,j,k) /= 0.0_dp) call fail('Repeated gas coordinate')
      ndens(i,j,k) = density
    end do
    call finish_input(gas)
  end subroutine read_gas

  subroutine check_sources()
    integer :: i
    logical :: used(n,n,n)
    if (NumSrc /= nsrc) call fail('Unexpected catalogue length')
    ! The reader shuffles the scheduling list. Restore deterministic traversal,
    ! keeping the native positions and normalized fluxes exactly as read.
    NormFlux(0) = 0.0_dp
    if (any(.not. ieee_is_finite(NormFlux)) .or. any(NormFlux < 0.0_dp)) call fail('Invalid native source rate')
    used = .false.
    do i = 1, NumSrc
      SrcSeries(i) = i
      if (any(srcpos(:,i) < 1) .or. any(srcpos(:,i) > n)) call fail('Source coordinate outside box')
      if (used(srcpos(1,i),srcpos(2,i),srcpos(3,i))) call fail('Repeated source coordinate')
      used(srcpos(1,i),srcpos(2,i),srcpos(3,i)) = .true.
      if (rank == 0) write(sources, '(4(I0,1X),ES26.17E3)') step, srcpos(:,i), NormFlux(i) * S_star
    end do
    if (rank == 0) flush(sources)
  end subroutine check_sources

  subroutine record_spectrum()
    integer :: sidecar
    real(dp) :: full, active
    character(len=1024) :: record
    full = sum(bb_photo_thick_table(0,:)) / S_star
    active = sum(bb_photo_thick_table(0,1:bb_FreqBnd_UpperLimit)) / S_star
    write(record, '(5(A,ES26.17E3),A)') &
         '{"stage":"native_initialized","sed_table_photons_over_nominal":', full, &
         ',"sed_transport_photons_over_nominal":', active, &
         ',"sed_omitted_tail_photons_over_nominal":', full - active, &
         ',"blackbody_temperature_K":', T_eff_nominal, ',"clumping_factor":', real(clumping,dp), '}'
    open(newunit=sidecar, file='results/native_initialization.json', status='new', action='write')
    write(sidecar, '(A)') trim(record)
    close(sidecar)
    write(*, '(A)') trim(record)
    flush(6)
  end subroutine record_spectrum

  subroutine verify_convergence()
    integer :: log_read, status, count, failed
    character(len=4096) :: line
    failed = 0
    if (rank == 0) then
      flush(logf)
      open(newunit=log_read, file='results/C2Ray.log', status='old', action='read', access='stream', form='formatted')
      count = 0
      do
        read(log_read, '(A)', pos=log_offset, iostat=status) line
        if (is_iostat_end(status)) exit
        if (status /= 0) call fail('Cannot inspect the C2-Ray log')
        inquire(unit=log_read, pos=log_offset)
        if (index(line, 'Multiple sources not converging') > 0) failed = 1
        if (index(line, 'Multiple sources convergence reached') > 0) count = count + 1
      end do
      close(log_read)
      if (count /= 1) failed = 1
    end if
#ifdef MPI
    call MPI_BCAST(failed, 1, MPI_INTEGER, 0, MPI_COMM_NEW, status)
    if (status /= 0) call fail('Convergence broadcast failed')
#endif
    if (failed /= 0) call fail('Native solver did not converge')
  end subroutine verify_convergence

  subroutine check_fields()
    if (any(.not. ieee_is_finite(xh)) .or. any(.not. ieee_is_finite(xhe))) call fail('Nonfinite H or He')
    if (any(xh < 0) .or. any(xh > 1) .or. any(xhe < 0) .or. any(xhe > 1)) call fail('Invalid species fractions')
    if (maxval(abs(sum(xh,dim=4) - 1.0_dp)) > 1.e-10_dp .or. &
        maxval(abs(sum(xhe,dim=4) - 1.0_dp)) > 1.e-10_dp) call fail('Species sums differ from unity')
    if (any(xh /= xh_intermed) .or. any(xhe /= xhe_intermed)) call fail('Incomplete native update')
    if (any(.not. ieee_is_finite(xh_av)) .or. any(.not. ieee_is_finite(xhe_av))) call fail('Invalid average fractions')
    if (any(.not. ieee_is_finite(phih_grid)) .or. any(.not. ieee_is_finite(phihe_grid)) .or. &
        any(.not. ieee_is_finite(phiheat))) call fail('Invalid radiation fields')
    if (any(.not. ieee_is_finite(temperature_grid(:,:,:,2))) .or. any(temperature_grid(:,:,:,2) <= 0)) &
         call fail('Invalid gas temperature')
  end subroutine check_fields

  subroutine export_state()
    real(dp) :: metadata(14)
    metadata = [elapsed, dt, zred, box_cm, sum(NormFlux(1:NumSrc))*S_star*dt, &
         total_ion, totrec, totcollisions, recomions, sum(photon_loss)*dt*real(product(mesh),dp), &
         LLS_loss*dt, dh0, dhe0, dhe2]
    write(states) metadata, ndens, xh(:,:,:,1), xhe(:,:,:,1), xhe(:,:,:,2), real(temperature_grid(:,:,:,2),dp), &
         xh_av(:,:,:,0), xhe_av(:,:,:,0), xhe_av(:,:,:,1), phih_grid, phihe_grid(:,:,:,0), phihe_grid(:,:,:,1), &
         phiheat, xhe_av(:,:,:,2)
    flush(states)
    write(*, '(A,I0,A,ES26.17E3,A,ES26.17E3,A)') '{"stage":"native_step_complete","step":', step, &
         ',"redshift_mid":', zred, ',"mean_xHII":', sum(xh(:,:,:,1)) / real(product(mesh),dp), '}'
    flush(6)
  end subroutine export_state

  subroutine fail(reason)
    character(len=*), intent(in) :: reason
    integer :: status
    write(error_unit, '(A)') trim(reason)
#ifdef MPI
    call MPI_ABORT(MPI_COMM_NEW, 2, status)
#endif
    error stop 2
  end subroutine fail
end program c2ray_catalog
