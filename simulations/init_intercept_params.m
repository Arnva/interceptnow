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

% [T_tot; tau_x; tau_y; tau_z] = M * [f1; f2; f3; f4]
d = p.arm_l / sqrt(2);
p.M = [ 1,   1,   1,   1;
    -d,  -d,   d,   d;
    -d,   d,   d,  -d;
    -p.c_tau, p.c_tau, -p.c_tau, p.c_tau];

% decoupled from cage spin
p.p0        = [0; 0; 1.5];
p.v0        = [6.0; 0; 0.5];
p.w0        = [0; 0; 0];      % inner frame after gimbal 
p.R0        = eye(3);
end