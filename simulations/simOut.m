%% run_intercept_diag.m
model = 'intercept_loop_v3';

if ~exist('params', 'var') || ~isstruct(params)
    params = init_intercept_params();
end
if ~bdIsLoaded(model)
    load_system(model);
end

% Turn on signal logging programmatically on key root lines (no GUI edits)
lines = find_system(model, 'SearchDepth', 1, 'FindAll', 'on', 'Type', 'line');
wanted = {'truth','target','r_I','v_rI','v_I','z_I','a_cmd','R_ID','T_tot','tau_B','Motor_Thrusts','z_k'};
for h = lines(:)'
    nm = get_param(h, 'Name');
    if any(strcmp(nm, wanted))
        srcPort = get_param(h, 'SrcPortHandle');
        if isscalar(srcPort) && ishandle(srcPort) && srcPort ~= -1
            set_param(srcPort, 'DataLogging', 'on', ...
                'DataLoggingNameMode', 'Custom', ...
                'DataLoggingName', nm);
        end
    end
end

in = Simulink.SimulationInput(model);
in = setModelParameter(in, 'StopTime', '20', ...
    'SignalLogging', 'on', ...
    'SignalLoggingName', 'logsout', ...
    'ReturnWorkspaceOutputs', 'on');
out = sim(in);

% Extract timeseries into a clean struct
S = struct();
t_ref = [];
ds = out.logsout;
for i = 1:ds.numElements
    el = ds.get(i);
    key = matlab.lang.makeValidName(el.Name);
    ts = el.Values;
    raw = ts.Data;
    if ndims(raw) == 3
        data = permute(raw, [3, 1, 2]);
        data = reshape(data, size(data, 1), []);
    elseif ismatrix(raw) && size(raw, 2) == numel(ts.Time) && size(raw, 1) > 1
        data = raw.';
    else
        data = reshape(raw, numel(ts.Time), []);
    end
    S.(key) = data;
    if isempty(t_ref), t_ref = ts.Time(:); end
end

% Print quick sanity numbers
if isfield(S, 'truth') && isfield(S, 'target')
    p_d = S.truth(:, 1:3);
    p_t = S.target(:, 1:3);
    rng = vecnorm(p_t - p_d, 2, 2);
    [min_r, idx] = min(rng);
    fprintf('Min range: %.3f m at t = %.3f s | Final truth finite: %d | Final Motor_Thrusts: [%s]\n', ...
        min_r, t_ref(idx), all(isfinite(S.truth(end,:))), num2str(S.Motor_Thrusts(end,:), '%.2f '));
end

% Plot diagnostics
figure('Name', 'Intercept Loop Diagnostics', 'Color', 'w');
tiledlayout(2, 2, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile;
if isfield(S, 'truth') && isfield(S, 'target')
    plot3(S.target(:,1), S.target(:,2), S.target(:,3), '--', 'LineWidth', 1.5); hold on;
    plot3(S.truth(:,1),  S.truth(:,2),  S.truth(:,3),  '-',  'LineWidth', 1.5);
    grid on; axis equal; xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
    legend('Target', 'Drone truth', 'Location', 'best'); title('3D Trajectories');
end

nexttile;
if isfield(S, 'truth') && isfield(S, 'target')
    plot(t_ref, rng, 'LineWidth', 1.5); hold on;
    if isfield(S, 'r_I')
        plot(t_ref, vecnorm(S.r_I(:,1:3), 2, 2), '--', 'LineWidth', 1.2);
        legend('True range', 'KF |r_I|', 'Location', 'best');
    end
    grid on; xlabel('Time (s)'); ylabel('Range (m)'); title('Range & KF Estimate');
end

nexttile;
if isfield(S, 'truth')
    plot(t_ref, S.truth(:,3), 'LineWidth', 1.5); hold on;
    if isfield(S, 'z_I'), plot(t_ref, S.z_I(:,1), '--', 'LineWidth', 1.2); end
    yline(params.guide.z_min, ':r', 'z_{min}');
    grid on; xlabel('Time (s)'); ylabel('Z (m)'); title('Altitude (Truth vs INS)');
end

nexttile;
if isfield(S, 'Motor_Thrusts')
    plot(t_ref, S.Motor_Thrusts, 'LineWidth', 1.2); hold on;
    yline(params.f_max, ':r', 'f_{max}');
    grid on; xlabel('Time (s)'); ylabel('Thrust (N)'); title('Motor Thrusts');
end