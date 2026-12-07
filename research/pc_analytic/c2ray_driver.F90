! External adapter for the pinned pyC2Ray hydrogen CPU kernels.
! Upstream raytracing.f90, photorates.f90 and chemistry.f90 are unmodified.
! Compile with GREY_NOTABLES and USE_SUBBOX. No recombination or collisions.
program pc_c2ray_reference
  use iso_fortran_env, only: int32, int64, real64, error_unit
  use ieee_arithmetic, only: ieee_is_finite
  use raytracing, only: do_all_sources, do_source
  use photorates, only: S_star
  use chemistry, only: doric
  use iso_c_binding, only: c_int
  implicit none
  interface
    function omp_team_size() bind(C,name="omp_get_num_threads") result(size)
      import :: c_int
      integer(c_int) :: size
    end function
    subroutine omp_dynamic(flag) bind(C,name="omp_set_dynamic")
      import :: c_int
      integer(c_int), value :: flag
    end subroutine
  end interface
  integer :: n, steps, nsrc, maxiter, input, output, stat, step, iter, i, j, k
  integer :: total_iter, subbox_size, option
  integer :: workers, actual_workers, worker
  logical :: omp_enabled
  real(real64), allocatable :: rate_work(:,:,:,:), heat_work(:,:,:,:), column_work(:,:,:,:), increment_work(:,:,:,:)
  real(real64), allocatable :: group_loss(:)
  integer(int64), allocatable :: group_tiles(:), group_full(:)
  integer(int32) :: header(4)
  integer(int64) :: tiled_calls, full_calls
  integer, allocatable :: positions(:,:), source_boxes(:)
  character(len=8) :: magic
  character(len=4096) :: input_path, output_path
  real(real64) :: dr, sigma, duration, tolerance, dt, loss_step, total_loss
  real(real64) :: err, rate_abs, emitted, actual_ions, initial_ions, primary, floor_x
  real(real64) :: controls(4), stats(8), dummy(2), loss_fraction
  real(real64), allocatable :: density(:,:,:), rates(:), x(:,:,:), av(:,:,:)
  real(real64), allocatable :: intermediate(:,:,:), next_average(:,:,:), gamma(:,:,:)
  real(real64), allocatable :: one_gamma(:,:,:), heat(:,:,:), columns(:,:,:), previous(:,:,:)
  character(len=32) :: iteration_option
  logical :: converged, precondition, tile_sources

  if (command_argument_count()<2 .or. command_argument_count()>5) &
       error stop 'Expected input.bin output.bin [--precondition] [--tile-sources] [--threads=N]'
  workers=1
  actual_workers=1
  omp_enabled=.false.
!$ omp_enabled=.true.
  precondition=.false.
  tile_sources=.false.
  do option=3,command_argument_count()
    call get_command_argument(option,iteration_option)
    select case(iteration_option)
    case ('--precondition')
      precondition=.true.
    case ('--tile-sources')
      tile_sources=.true.
    case default
      if (index(iteration_option,'--threads=')/=1) error stop 'Unknown C2-Ray option'
      read(iteration_option(11:),*,iostat=stat) workers
      if (stat/=0 .or. workers<1 .or. workers>32) error stop 'Expected 1-32 source threads'
      if (workers>1 .and. .not.omp_enabled) error stop 'Source parallelism requires an OpenMP build'
    end select
  enddo
  call get_command_argument(1,input_path)
  call get_command_argument(2,output_path)
  open(newunit=input,file=trim(input_path),status='old',access='stream', &
       form='unformatted',action='read',convert='little_endian',iostat=stat)
  if (stat /= 0) error stop 'Cannot open input'
  read(input,iostat=stat) magic,header,controls
  if (stat /= 0 .or. (magic /= 'PC2REF01' .and. magic /= 'PC2REF02')) error stop 'Invalid reference input'
  n=header(1); steps=header(2); nsrc=header(3); maxiter=header(4)
  dr=controls(1); sigma=controls(2); duration=controls(3); tolerance=controls(4)
  if (n<3 .or. steps<1 .or. nsrc<1 .or. maxiter<1) error stop 'Invalid sizes'
  if (any(.not.ieee_is_finite(controls)) .or. any(controls<=0)) error stop 'Invalid controls'
  subbox_size=n
  loss_fraction=0.0_real64
  if (magic=='PC2REF02') then
    read(input,iostat=stat) subbox_size,loss_fraction
    if (stat/=0) error stop 'Truncated subbox controls'
  endif
  if (subbox_size<1 .or. subbox_size>n) error stop 'Invalid subbox size'
  if (.not.ieee_is_finite(loss_fraction) .or. loss_fraction<0 .or. loss_fraction>=1) &
       error stop 'Invalid subbox loss fraction'
  allocate(positions(3,nsrc),rates(nsrc),density(n,n,n),x(n,n,n),av(n,n,n))
  allocate(intermediate(n,n,n),next_average(n,n,n),gamma(n,n,n),previous(n,n,n))
  if (workers==1) allocate(one_gamma(n,n,n),heat(n,n,n),columns(n,n,n))
  read(input,iostat=stat) density,positions,rates
  close(input)
  if (stat/=0 .or. any(.not.ieee_is_finite(density)) .or. any(density<=0)) error stop 'Invalid density'
  if (any(.not.ieee_is_finite(rates)) .or. any(rates<0)) error stop 'Invalid rates'
  if (any(positions<1) .or. any(positions>n)) error stop 'Invalid source positions'
  if (workers>1) then
    ! The tracer carries source-local columns. Each worker also keeps its own
    ! accumulated rates and scratch arrays. Density and average opacity are read-only.
!$  call omp_dynamic(0_c_int)
    allocate(rate_work(n,n,n,workers),heat_work(n,n,n,workers),column_work(n,n,n,workers))
    allocate(increment_work(n,n,n,workers),group_loss(workers),group_tiles(workers),group_full(workers))
!$omp parallel num_threads(workers)
!$omp single
!$  actual_workers=omp_team_size()
!$omp end single
!$omp end parallel
    if (actual_workers/=workers) then
      write(error_unit,'(A,I0,A,I0)') 'Requested source threads=',workers,', actual OpenMP team=',actual_workers
      error stop 'OpenMP source-team size mismatch'
    endif
  endif
  write(*,'(A,1X,I0)') 'native_source_threads',actual_workers
  tiled_calls=0_int64
  full_calls=0_int64
  if (tile_sources) then
    allocate(source_boxes(nsrc))
    source_boxes=1
  endif
  x=0.0_real64
  dt=duration/real(steps,real64)
  dummy=0.0_real64
  floor_x=1.0e-14_real64
  initial_ions=0.0_real64
  total_loss=0.0_real64
  primary=0.0_real64
  total_iter=0
  err=0.0_real64

  do step=1,steps
    av=x
    previous=x
    converged=.false.
    do iter=1,maxiter
      ! The division by neutral density in upstream requires an interior
      ! time-average. This is a numerical opacity floor, not extra sources.
      av=min(av,1.0_real64-floor_x)
      if (workers==1) then
        call trace_sources(1,1,gamma,heat,columns,one_gamma,loss_step,tiled_calls,full_calls)
      else
        group_tiles=0_int64
        group_full=0_int64
!$omp parallel do num_threads(workers) schedule(static)
        do worker=1,workers
          call trace_sources(worker,workers,rate_work(:,:,:,worker),heat_work(:,:,:,worker), &
               column_work(:,:,:,worker),increment_work(:,:,:,worker),group_loss(worker), &
               group_tiles(worker),group_full(worker))
        enddo
!$omp end parallel do
        gamma=0.0_real64
        loss_step=0.0_real64
        ! Fixed source partition and deterministic accumulation order within a thread count.
        do worker=1,workers
          gamma=gamma+rate_work(:,:,:,worker)
          loss_step=loss_step+group_loss(worker)
        enddo
        tiled_calls=tiled_calls+sum(group_tiles)
        full_calls=full_calls+sum(group_full)
      endif
      if (any(.not.ieee_is_finite(gamma)) .or. any(gamma<0)) error stop 'Invalid native rates'
      do k=1,n
        do j=1,n
          do i=1,n
            if (gamma(i,j,k)==0.0_real64) then
              ! Native doric forms 0/0 when every physical rate is disabled.
              ! The exact zero-rate branch is unchanged state.
              intermediate(i,j,k)=x(i,j,k)
              next_average(i,j,k)=x(i,j,k)
            else
              call doric(x(i,j,k),dt,1.0e4_real64,0.0_real64,gamma(i,j,k), &
                   0.0_real64,0.0_real64,0.0_real64,0.0_real64,1.0_real64, &
                   intermediate(i,j,k),next_average(i,j,k))
            endif
          enddo
        enddo
      enddo
      if (any(.not.ieee_is_finite(intermediate)) .or. &
          any(.not.ieee_is_finite(next_average))) error stop 'Invalid native chemistry'
      err=max(maxval(abs(next_average-av)),maxval(abs(intermediate-previous)))
      if (err<=tolerance) then
        converged=.true.
        exit
      endif
      ! Damping changes the fixed-point iteration, not its converged equations.
      previous=intermediate
      if (precondition) then
        do k=1,n
          do j=1,n
            do i=1,n
              av(i,j,k)=opacity_guess(x(i,j,k),av(i,j,k),next_average(i,j,k), &
                   gamma(i,j,k)*dt,density(i,j,k)*sigma*dr*0.5_real64)
            enddo
          enddo
        enddo
      else
        av=0.5_real64*(av+next_average)
      endif
    enddo
    if (.not.converged) then
      write(error_unit,*) 'C2-Ray iteration failed',step,err
      error stop 'C2-Ray reference failed convergence'
    endif
    total_iter=total_iter+iter
    rate_abs=sum(gamma*density*(1.0_real64-av))*dr**3*dt
    primary=primary+rate_abs
    total_loss=total_loss+loss_step*dt
    x=intermediate
    if (any(x<0.0_real64) .or. any(x>1.0_real64)) error stop 'Unphysical native state'
    write(*,'(A,I0,A,I0,A,ES13.5,A,ES13.5)') 'step=',step,' iterations=',iter, &
         ' mean_xHII=',sum(x)/real(n**3,real64),' iteration_change=',err
    flush(6)
  enddo
  if (tile_sources) write(*,'(A,1X,I0,1X,I0)') 'native_source_tile_counts',tiled_calls,full_calls
  emitted=sum(rates)*duration
  actual_ions=sum(density*x)*dr**3
  stats=[emitted,initial_ions,actual_ions,total_loss,primary,err, &
         minval(x),maxval(x)]
  open(newunit=output,file=trim(output_path),status='new',access='stream', &
       form='unformatted',action='write',convert='little_endian',iostat=stat)
  if (stat/=0) error stop 'Cannot create reference output'
  write(output) 'PC2OUT01',int([n,steps,total_iter,1],int32),stats,x,gamma
  close(output)
contains
  subroutine trace_sources(first,stride,gamma,heat,columns,one_gamma,loss_step,tiled_calls,full_calls)
    integer, intent(in) :: first,stride
    real(real64), intent(out) :: gamma(n,n,n),heat(n,n,n),columns(n,n,n),one_gamma(n,n,n),loss_step
    integer(int64), intent(inout) :: tiled_calls,full_calls
    real(real64) :: norm(1), loss
    integer :: src,nbox,radius
    logical :: accepted
    gamma=0.0_real64
    if (tile_sources) heat=0.0_real64
    loss_step=0.0_real64
    do src=first,nsrc,stride
      if (rates(src)==0.0_real64) cycle
      norm(1)=rates(src)/S_star
      if (tile_sources) then
        ! Start at the previous trace radius. A tile is accepted only if the
        ! native source would stop there under the original loss threshold.
        radius=subbox_size
        do while (radius<subbox_size*source_boxes(src))
          radius=2*radius
        enddo
        accepted=.false.
        do while (2*radius+1<n)
          call trace_tile(2*radius+1,positions(:,src),norm,accepted,nbox,loss,gamma)
          if (accepted) exit
          radius=2*radius
        enddo
        if (accepted) then
          tiled_calls=tiled_calls+1_int64
        else
          full_calls=full_calls+1_int64
          nbox=0
          loss=0.0_real64
          call do_source(norm,positions(:,src:src),1,n,subbox_size,columns,sigma,dr,density,av, &
               gamma,heat,real(loss_fraction),nbox,loss,dummy,dummy,dummy,dummy, &
               -20.0_real64,1.0_real64,huge(1.0_real64)**0.25_real64,2,1,n,n,n)
        endif
        source_boxes(src)=nbox
      else
        one_gamma=0.0_real64
        heat=0.0_real64
        columns=0.0_real64
        ! Call with one source at a time and sum rates before chemistry.
        ! This avoids upstream's normflux(NumSrc) indexing for unequal sources
        ! without editing the author's transport expressions or source list.
        call do_all_sources(norm,positions(:,src:src),n,subbox_size,columns,sigma,dr,density,av, &
             one_gamma,heat,nbox,loss,real(loss_fraction),dummy,dummy,dummy,dummy, &
             -20.0_real64,1.0_real64,huge(1.0_real64)**0.25_real64,2,1,n,n,n)
        gamma=gamma+one_gamma
      endif
      loss_step=loss_step+loss
    enddo
  end subroutine

  subroutine trace_tile(m,source_pos,strength,accepted,boxes,surface_loss,gamma)
    real(real64), intent(inout) :: gamma(n,n,n)
    integer, intent(in) :: m,source_pos(3)
    real(real64), intent(in) :: strength(1)
    logical, intent(out) :: accepted
    integer, intent(out) :: boxes
    real(real64), intent(out) :: surface_loss
    real(real64) :: local_density(m,m,m),local_average(m,m,m),photo(m,m,m)
    real(real64) :: local_heat(m,m,m),local_columns(m,m,m)
    integer :: ix(m),iy(m),iz(m),i,j,k,centre(3,1),half_width

    ! The odd tile contains both sides of the complete source-centred subbox.
    ! Its interior receives the exact periodic parent density and opacity.
    half_width=m/2
    centre=half_width+1
    do i=1,m
      ix(i)=1+modulo(source_pos(1)+i-half_width-2,n)
      iy(i)=1+modulo(source_pos(2)+i-half_width-2,n)
      iz(i)=1+modulo(source_pos(3)+i-half_width-2,n)
    enddo
    do k=1,m
      do j=1,m
        do i=1,m
          local_density(i,j,k)=density(ix(i),iy(j),iz(k))
          local_average(i,j,k)=av(ix(i),iy(j),iz(k))
        enddo
      enddo
    enddo
    photo=0.0_real64
    local_heat=0.0_real64
    boxes=0
    surface_loss=0.0_real64
    call do_source(strength,centre,1,m,subbox_size,local_columns,sigma,dr,local_density,local_average, &
         photo,local_heat,real(loss_fraction),boxes,surface_loss,dummy,dummy,dummy,dummy, &
         -20.0_real64,1.0_real64,huge(1.0_real64)**0.25_real64,2,1,m,m,m)
    accepted=surface_loss<=real(loss_fraction)*strength(1)*S_star
    if (.not.accepted) return
    do k=1,m
      do j=1,m
        do i=1,m
          gamma(ix(i),iy(j),iz(k))=gamma(ix(i),iy(j),iz(k))+photo(i,j,k)
        enddo
      enddo
    enddo
  end subroutine

  pure real(real64) function opacity_guess(old_x,average_x,native_average,rate_dt,tau) result(guess)
    real(real64), intent(in) :: old_x,average_x,native_average,rate_dt,tau
    real(real64) :: q0,q,lo,hi,trial,trial_rate_dt,average_factor,incident
    integer :: iteration

    ! For neutral fraction q, the half-cell approximation to absorbed photons
    ! scales as 1-exp(-tau*q). Freeze the incident intensity at the native
    ! rate and solve the resulting local time-average as an iteration guess.
    ! Ray tracing and doric still evaluate the full residual before acceptance.
    q0=1.0_real64-old_x
    q=max(1.0e-14_real64,1.0_real64-average_x)
    guess=native_average
    if (q0<=1.0e-14_real64 .or. rate_dt<=0.0_real64) return
    guess=0.5_real64*(average_x+native_average)
    if (tau*q<=tiny(tau)) return
    incident=rate_dt*q/one_minus_exp(tau*q)
    if (.not.ieee_is_finite(incident)) return
    lo=0.0_real64
    hi=q0
    do iteration=1,43
      trial=0.5_real64*(lo+hi)
      trial_rate_dt=(incident*one_minus_exp(tau*trial))/trial
      average_factor=1.0_real64
      if (trial_rate_dt>=1.0e-8_real64) average_factor=one_minus_exp(trial_rate_dt)/trial_rate_dt
      if (q0*average_factor>trial) then
        lo=trial
      else
        hi=trial
      endif
    enddo
    guess=1.0_real64-(0.1_real64*q+0.9_real64*(0.5_real64*(lo+hi)))
  end function

  pure real(real64) function one_minus_exp(value)
    real(real64), intent(in) :: value
    if (value<1.0e-6_real64) then
      one_minus_exp=value*(1.0_real64-value*(0.5_real64-value/6.0_real64))
    else
      one_minus_exp=1.0_real64-exp(-value)
    endif
  end function
end program pc_c2ray_reference
