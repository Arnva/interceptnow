function p = init_intercept_params()
p.dt        = 0.005;
p.g         = 9.80665;
p.m         = 1.10;
p.IB        = diag([0.012, 0.012, 0.020]);
p.arm_l     = 0.14;
p.c_tau     = 0.015;
p.rho       = 1.225;
p.Cd        = 0.65;
p.A_ref     = 0.06;
p.tau_m     = 0.02;
p.f_max     = 8.0;

% Decoupled from cage spin (initial drone state)
p.p0        = [0; 0; 1.5];
p.v0        = [6.0; 0; 0.5];
p.w0        = [0; 0; 0];      % inner frame after gimbal
p.R0        = eye(3);

% Target kinematics (inertial frame)
p.target.p0     = [10; 0; 2];
p.target.v0     = [1; 0; 0];
p.target.w1     = 1.0;
p.target.omega1 = 0.5;
p.target.n1     = [0; 1; 0];
p.target.w2     = 0.5;
p.target.omega2 = 0.8;
p.target.phi    = 0.0;
p.target.n2     = [0; 0; 1];

p.imu.gyro_bias  = [0; 0; 0];
p.imu.accel_bias = [0; 0; 0];
p.imu.gyro_std   = 0.002;
p.imu.accel_std  = 0.02;

p.tof.h_max = 12.0;
p.tof.std   = 0.03;
p.tof.dt    = p.dt;

p.cam.fov_deg    = 100; % full FOV (100 deg, 50 deg halfangle)
p.cam.R_BC       = eye(3);
p.cam.range_bias = 0.0;
p.cam.sigma_r    = 0.05;
p.cam.sigma_b    = 0.01;
p.cam.dt         = p.dt;

p.kf.dt    = p.dt;  % KF propagation
p.kf.x0    = [p.target.p0 - p.p0; p.target.v0 - p.v0];
p.kf.P0    = diag([4, 4, 4, 4, 4, 4]);
p.kf.q_pos = 0.05;
p.kf.q_vel = 0.5;
p.kf.R_cam = diag([0.2^2, 0.2^2, 0.2^2]);

% giudance +speed schedule
p.guide.RS0         = 2.0;   
p.guide.RS1         = 10.0;  
p.guide.Vdes        = 8.0; 
p.guide.vterm       = 3.0; 
p.guide.Vre         = 4.0;    
p.guide.turn_active = false;  

% Minimum altitude barrier
p.guide.z_min        = 0.5; 
p.guide.R_barrier_off = 1.0;  
p.guide.Kfz          = 8.0;   
p.guide.Kfd          = 4.0;  

% PIP / PN guidance
p.guide.Kv  = 2.0;  
p.guide.NPN = 3.0;
p.guide.Ksp = 1.5;   
p.guide.mode = 0; % 'auto:0' or 'PIP:1' or 'PN:2'

% Acceleration limit
p.guide.a_max = 12.0;

% Geometric attitude controller
p.ctrl.KR = diag([6.0, 6.0, 2.0]);
p.ctrl.KW = diag([1.2, 1.2, 0.4]); 

% [T_tot; tau_x; tau_y; tau_z] = M * [f1; f2; f3; f4]
d = p.arm_l / sqrt(2);
p.M = [ 1,        1,         1,        1;
    -d,       -d,         d,        d;
    -d,        d,         d,       -d;
    -p.c_tau,  p.c_tau, -p.c_tau,  p.c_tau];
end