%% main_krob_synthesis.m
% V8 Stage 1 (krob3, Path A): Joint LPV Karimi-Krob residual robust synthesis
%
% Path A: Krob is positioned as a residual protector, not a behavior shaper.
% The pipeline distinguishes:
%   H_rec  = G_taus / (1 - alpha_s)    using id_params (the CFG-aware
%                                       reconstruction; "what we expect")
%   H_meas = G_taus / (1 - alpha_s_c)  using id_comp = (1+eps)*id_params
%                                       (the IMPLEMENTED loop; "what we get")
%   Delta_m = H_meas/H_rec - 1         multiplicative residual mismatch
%   W_Delta = safety * max_i |Delta_m^(i)|  uncertainty envelope
%
% Krob is then synthesized to rejector residual on H_rec, with a small-gain
% robust-stability constraint  ||W_Delta * T_r||_inf <= gamma_RS  forcing
% gamma_RS < 1 against the Delta envelope.
%
% Synthesis details:
%   1. JOINT LPV synthesis. All vertices solved in a single SDP with a
%      shared gamma. Per-vertex theta^(i) decision variables (3-dim each).
%   2. SINGLE-INPUT Krob: only tau_s feedback (F_1). Multi-input variants
%      with theta_m_dot, theta_l_dot feedback removed -- those signals are
%      already part of the model-based compensation block.
%   3. Four channels in the cost:
%        |W_S * S|, |W_u * F_1 * S|, |W_T * T|, |W_Delta * T|
%      The first three handle nominal performance; the fourth is the Path A
%      robust-stability margin against compensation mismatch.
%   4. Per-vertex warmup phase to prevent vertex bias under shared gamma.
%   5. Barycentric LPV interpolation for runtime use.
%   6. Held-out vertex validation at rho values not used in synthesis.
%   7. 4x4 diagnostic plot incl. Delta_m/W_Delta envelope and RS margin.
%
% Pipeline:
%   1.  FRF data at scheduling vertices
%   2.  System ID (id_params)
%   2b. Apply mismatch -> id_comp  (Path A simulation of bench reality)
%   3a. H_rec   from id_params
%   3b. H_meas  from id_comp
%   3c. Delta_m, W_Delta envelope
%   4.  JOINT Karimi LMI synthesis (4 channels including W_Delta)
%   5.  Held-out vertex validation via interpolation
%   6.  Diagnostics + summary
%
% Requirements: MATLAB R2020a+, YALMIP, MOSEK or SDPT3.

function main_krob_synthesis_pk_subplot_export()

    %% Configuration
    cfg = config();

    fprintf('========================================\n');
    fprintf('  Joint LPV Karimi-Krob synthesis (v3)\n');
    fprintf('========================================\n\n');

    %% Step 1: FRF data
    fprintf('Step 1: Generating FRF data\n');
    [G_m_data, G_l_data] = generate_frf_data(cfg.rho_vertices, cfg);

    %% Step 2: System ID
    fprintf('\nStep 2: System Identification\n');
    id_params = system_id(G_m_data, G_l_data, cfg);
    print_id_results(id_params, cfg);

    %% Step 2b: Compensation parameters with intentional mismatch (Path A)
    mp_disp = cfg.comp_mismatch_pct;
    if isscalar(mp_disp.Jl)
        Jl_str = sprintf('%+.1f%%', mp_disp.Jl);
    else
        Jl_str = sprintf('[%s]%%', strjoin(arrayfun(@(x) sprintf('%+.0f', x), ...
                                                     mp_disp.Jl, 'UniformOutput', false), ','));
    end
    fprintf(['\nStep 2b: Compensation mismatch:  ' ...
             'Jm=%+.1f%%, Bm=%+.1f%%, Jl=%s, Bl=%+.1f%%\n'], ...
            mp_disp.Jm, mp_disp.Bm, Jl_str, mp_disp.Bl);
    id_comp = apply_comp_mismatch(id_params, cfg);

    %% Step 3: Residual plant H_rec  (cfg-aware, what we EXPECT)
    fprintf('\nStep 3a: Reconstructed compensated plant H_rec^(i)\n');
    H_rec = compute_H(G_m_data, G_l_data, id_params, cfg.rho_vertices, cfg);

    %% Step 3b: Implemented compensated plant H_meas (id_comp, what we GET)
    fprintf('Step 3b: Implemented compensated plant H_meas^(i)\n');
    H_meas = compute_H_meas(G_m_data, G_l_data, id_params, id_comp, ...
                            cfg.rho_vertices, cfg);

    %% Step 3c: Multiplicative residual Delta_m and uncertainty envelope W_Delta
    fprintf('Step 3c: Multiplicative residual Delta_m and W_Delta envelope\n');
    [Delta_m, W_Delta_v] = compute_W_Delta(H_rec, H_meas, cfg);

    %% Step 4: JOINT Karimi LMI synthesis (now with W_Delta robust-stability channel)
    fprintf('\nStep 4: Joint LPV Karimi LMI synthesis (Path A: 4 channels + Hurwitz LMI)\n');
    [theta_per_vertex, gamma_opt, gamma_breakdown] = ...
        karimi_synthesis_joint(H_rec, G_m_data, G_l_data, id_params, ...
                               id_comp, W_Delta_v, cfg);

    krob_per_vertex = cell(cfg.n_vertices, 1);
    for vi = 1:cfg.n_vertices
        krob_per_vertex{vi} = struct(...
            'theta', theta_per_vertex(:, vi), ...
            'gamma', gamma_opt, ...
            'rho',   cfg.rho_vertices(vi));
    end
    fprintf(['  Joint gamma = %.4f  ' ...
             '(gS=%.3f, gu=%.3f, gT=%.3f, gRS=%.3f)\n'], ...
            gamma_opt, gamma_breakdown.gS, gamma_breakdown.gu, ...
            gamma_breakdown.gT, gamma_breakdown.gRS);
    if gamma_breakdown.gRS < 1
        fprintf('  Robust stability: gRS = %.3f < 1  PASS\n', gamma_breakdown.gRS);
    else
        fprintf('  Robust stability: gRS = %.3f >= 1  FAIL (Delta_m too large for current Krob)\n', ...
                gamma_breakdown.gRS);
    end

    % Closed-loop Hurwitz verification (post-synthesis)
    A_basis_chk = build_Acl_basis(cfg, id_params, id_comp);
    [is_hurwitz, max_re_cl, eig_cl] = check_hurwitz(theta_per_vertex, A_basis_chk);
    fprintf('  Closed-loop Hurwitz check (synthesis vertices):\n');
    for vi = 1:cfg.n_vertices
        fprintf('    rho=%.3f:  max Re(eig) = %+.3e\n', ...
                cfg.rho_vertices(vi), max(real(eig_cl{vi})));
    end
    if is_hurwitz
        fprintf('  All vertices Hurwitz STABLE\n');
    else
        fprintf('  WARNING: closed-loop UNSTABLE at some vertex (max Re=%+.3e)\n', max_re_cl);
    end

    %% Step 5: Held-out vertex validation
    fprintf('\nStep 5: Held-out vertex validation\n');
    heldout = validate_heldout(krob_per_vertex, id_params, id_comp, cfg);

    %% Step 5b: Frequency-point sanity table
    fprintf('\nStep 5b: Frequency-point numerical table\n');
    debug_print_freq_table(krob_per_vertex, G_m_data, G_l_data, id_params, cfg);

    %% Step 6: Diagnostics
    fprintf('\nStep 6: Generating diagnostic plots\n');
    plot_results(krob_per_vertex, H_rec, H_meas, Delta_m, W_Delta_v, ...
                 G_m_data, G_l_data, id_params, heldout, gamma_breakdown, cfg);

    fprintf('\nStep 6b: Writing transfer function summary\n');
    print_tf_summary(krob_per_vertex, gamma_breakdown, heldout, cfg);

    %% Save
    save('krob_results.mat', 'krob_per_vertex', 'id_params', 'id_comp', ...
         'heldout', 'gamma_breakdown', 'H_rec', 'H_meas', 'Delta_m', ...
         'W_Delta_v', 'cfg');
    fprintf('\nResults saved to krob_results.mat\n');
    fprintf('\n========================================\n');
    fprintf('  Synthesis complete\n');
    fprintf('========================================\n');
end


%% ============================================================
%  Configuration
%  ============================================================
function cfg = config()
    % Plant (true values, only for FRF generation)
    cfg.true.Jm     = 3.0956e-4;
    cfg.true.Bm     = 6.3513e-4;
    cfg.true.Ks     = 2.2;
    cfg.true.Jl_nom = 2.5653e-4;
    cfg.true.Bl_nom = 1.5e-3;

    % Scheduling vertices (synthesis)
    cfg.rho_vertices = [0.85, 1.0, 1.15];
    cfg.n_vertices   = length(cfg.rho_vertices);

    % Held-out vertices for validation (between synthesis vertices)
    cfg.rho_heldout  = [0.925, 1.075];

    % Frequency grids
    cfg.freq_id  = logspace(log10(1), log10(200), 200);
    cfg.freq_lmi = logspace(log10(1), log10(200), 30);

    % FRF noise
    cfg.noise_std = 0.005;

    % Krob structure: F_i(s) = N_i(s)/D_c(s),  N_i = a0 + a1 s + a2 s^2
    cfg.Dc_poles = [80, 150, 200, 600];

    % Performance weights ----------------------------------------
    % W_S: low-freq sensitivity (relaxed vs krob3 v1: avoid fighting
    % spring resonance at ~84 rad/s, lower DC gain)
    cfg.W_S = struct('omega_b', 15.0,  'M', 4.0,  'eps', 0.05);   % DC gain ~ 1/eps/M = 5
    % W_u: HF effort on each F_i
    cfg.W_u = struct('omega_b', 500.0, 'M', 10.0, 'eps', 0.01);
    % W_T: HF complementary sensitivity bound.
    % Forces |T_r| small at HF, prevents Krob from amplifying noise above
    % the spring resonance. DC gain 1/M = 0.25, HF gain 1/eps = 100.
    cfg.W_T = struct('omega_b', 200.0, 'M', 4.0,  'eps', 0.01);
    cfg.theta_sim_lambda = 1e-16;

    % --- Path A: residual robust stability ---------------------
    % Per-parameter mismatch policy (compensation parameters):
    %   Jm: exact (0%) - well-known motor inertia
    %   Bm: -10%        - underestimate (stabilizing direction)
    %   Jl: [-10, 10, 30]  PER-VERTEX (length must match n_vertices)
    %                       - load inertia is the most uncertain parameter
    %                       - LPV scheduling already covers Jl's nominal range,
    %                         this captures additional mismatch on top
    %   Bl: -10%        - underestimate (stabilizing direction)
    cfg.comp_mismatch_pct  = struct( ...
        'Jm',   0, ...
        'Bm', -10, ...
        'Jl', [-5, 5, 10], ...     % must match cfg.rho_vertices length
        'Bl', -10);
    cfg.WDelta_safety      = 1.2;    % multiplier on max|Delta_m| envelope

    % LMI iteration
    cfg.n_outer    = 2;       % Karimi inner outer iters PER PK pass (was 5)
    cfg.n_bisect   = 25;
    cfg.gamma_tol  = 0.005;
    cfg.tr_init_frac = 0.05;
    cfg.tr_grow    = 1.3;
    cfg.tr_shrink  = 0.5;
    cfg.tr_min     = 1e-2;

    % --- PK alternation for closed-loop Hurwitz stability ----
    % After each Karimi inner solve, refresh the common Lyapunov matrix P.
    % Initial theta is set to zero (uncontrolled plant + comp must be Hurwitz).
    cfg.pk.n_outer       = 10;     % max PK outer iterations
    cfg.pk.eps_lyap      = 1e-3;   % strictness on -eps*I (Hurwitz margin)
    cfg.pk.eps_P         = 1e-6;   % P >= eps_P * I  positivity margin
    cfg.pk.eps_retry     = [1e-3, 1e-4, 1e-6, 1e-9];  % retry shrink sequence
    cfg.pk.use_init_zero = false;  % use initial_theta() then shrink if unstable

    % Initial controller (used only when use_init_zero=false)
    cfg.init.omega_c = 80.0;

    % Solver
    cfg.solver  = 'mosek';
    cfg.verbose = 1;
end


%% ============================================================
%  FRF generation (analytical + multiplicative noise)
%  ============================================================
function [G_m_data, G_l_data] = generate_frf_data(rho_vec, cfg)
    n = length(rho_vec);
    G_m_data = cell(n, 1);
    G_l_data = cell(n, 1);
    rng(42);
    for vi = 1:n
        rho = rho_vec(vi);
        [G_m, G_l] = plant_frf_analytic( ...
            cfg.true.Jm, cfg.true.Bm, cfg.true.Ks, ...
            rho * cfg.true.Jl_nom, cfg.true.Bl_nom, cfg.freq_id);
        n_m = cfg.noise_std * abs(G_m) .* (randn(size(G_m)) + 1i*randn(size(G_m)));
        n_l = cfg.noise_std * abs(G_l) .* (randn(size(G_l)) + 1i*randn(size(G_l)));
        G_m_data{vi} = G_m + n_m;
        G_l_data{vi} = G_l + n_l;
        fprintf('  rho=%.3f: %d freq points\n', rho, length(cfg.freq_id));
    end
end

function [G_m, G_l] = plant_frf_analytic(Jm, Bm, Ks, Jl, Bl, freq)
    s   = 1i * freq(:).';
    Dl  = Jl*s.^2 + Bl*s + Ks;
    Dms = Jm*s.^2 + Bm*s + Ks;
    den = Dms .* Dl - Ks^2;
    G_m = Dl ./ den;
    G_l = (Ks ./ Dl) .* G_m;
end


%% ============================================================
%  System ID  (unchanged — shared Jm,Bm,Ks; per-vertex Jl,Bl)
%  ============================================================
function id = system_id(G_m_data, G_l_data, cfg)
    [~, idx_nom] = min(abs(cfg.rho_vertices - 1.0));
    G_m_nom = G_m_data{idx_nom};
    G_l_nom = G_l_data{idx_nom};

    x0 = [cfg.true.Jm; cfg.true.Bm; cfg.true.Ks; ...
          cfg.true.Jl_nom; cfg.true.Bl_nom];
    lb = 0.5 * x0; ub = 2.0 * x0;

    opts = optimoptions('lsqnonlin','Display','off',...
                        'FunctionTolerance',1e-12,'StepTolerance',1e-12);
    fun_nom = @(x) frf_residual(x(1),x(2),x(3),x(4),x(5),...
                                G_m_nom,G_l_nom,cfg.freq_id);
    x_nom = lsqnonlin(fun_nom, x0, lb, ub, opts);

    Jl_arr = zeros(cfg.n_vertices, 1);
    Bl_arr = zeros(cfg.n_vertices, 1);
    for vi = 1:cfg.n_vertices
        rho = cfg.rho_vertices(vi);
        x0_v = [rho * x_nom(4); x_nom(5)];
        lb_v = 0.5 * x0_v; ub_v = 2.0 * x0_v;
        fun = @(x) frf_residual(x_nom(1),x_nom(2),x_nom(3),x(1),x(2),...
                                G_m_data{vi},G_l_data{vi},cfg.freq_id);
        x_v = lsqnonlin(fun, x0_v, lb_v, ub_v, opts);
        Jl_arr(vi) = x_v(1);
        Bl_arr(vi) = x_v(2);
    end

    id = struct('Jm', x_nom(1), 'Bm', x_nom(2), 'Ks', x_nom(3), ...
                'Jl', Jl_arr, 'Bl', Bl_arr);
end

function r = frf_residual(Jm, Bm, Ks, Jl, Bl, G_m_meas, G_l_meas, freq)
    [G_m_mod, G_l_mod] = plant_frf_analytic(Jm,Bm,Ks,Jl,Bl,freq);
    rm = (G_m_mod - G_m_meas) ./ abs(G_m_meas);
    rl = (G_l_mod - G_l_meas) ./ abs(G_l_meas);
    r  = [real(rm(:)); imag(rm(:)); real(rl(:)); imag(rl(:))];
end

function print_id_results(id, cfg)
    fprintf('  Identified parameters:\n');
    fprintf('    Jm = %.4e (true %.4e, err %+.2f%%)\n', ...
            id.Jm, cfg.true.Jm, (id.Jm-cfg.true.Jm)/cfg.true.Jm*100);
    fprintf('    Bm = %.4e (true %.4e, err %+.2f%%)\n', ...
            id.Bm, cfg.true.Bm, (id.Bm-cfg.true.Bm)/cfg.true.Bm*100);
    fprintf('    Ks = %.4e (true %.4e, err %+.2f%%)\n', ...
            id.Ks, cfg.true.Ks, (id.Ks-cfg.true.Ks)/cfg.true.Ks*100);
    fprintf('  Per-vertex load parameters:\n');
    for vi = 1:cfg.n_vertices
        rho = cfg.rho_vertices(vi);
        Jl_t = rho * cfg.true.Jl_nom;
        Bl_t = cfg.true.Bl_nom;
        fprintf('    rho=%.3f: Jl=%.4e (err %+.2f%%), Bl=%.4e (err %+.2f%%)\n', ...
                rho, id.Jl(vi), (id.Jl(vi)-Jl_t)/Jl_t*100, ...
                id.Bl(vi), (id.Bl(vi)-Bl_t)/Bl_t*100);
    end
end


%% ============================================================
%  Residual plant H^(i) under Calanca compensation
%
%  Generic compute_H: takes any 'id' struct (could be id_params or id_comp)
%  and returns the residual TF computed *as if* that struct gave the truth.
%  ============================================================
function H_data = compute_H(G_m_data, G_l_data, id, rho_vec, cfg)
    n = length(rho_vec);
    H_data = cell(n, 1);
    s = 1i * cfg.freq_id(:).';
    for vi = 1:n
        G_m = G_m_data{vi};  G_l = G_l_data{vi};
        G_taus = id.Ks * (G_m - G_l);
        if length(id.Jl) >= vi && length(id.Bl) >= vi
            Jl_v = id.Jl(vi);  Bl_v = id.Bl(vi);
        else
            error('compute_H: id.Jl/id.Bl size mismatch with rho_vec');
        end
        p1 = id.Bm;
        p2 = id.Jm / Jl_v;
        p3 = id.Jm * Bl_v / Jl_v;
        alpha_s = (1+p2)*G_taus + p1.*s.*G_m - p3.*s.*G_l;
        H_data{vi} = G_taus ./ (1 - alpha_s);
    end
end


%% ============================================================
%  Path A: apply intentional bias to ID parameters for compensation
%
%  In real bench experiments, the compensation block uses parameter
%  estimates that differ from the true plant by some unknown amount.
%  In simulation we make this explicit per parameter:
%    id_comp.X = (1 + comp_mismatch_pct.X/100) * id.X
%  Per-parameter policy:
%    - Jm, Jl can be over- or under-estimated (preserves Jm/Jl ratio
%      under uniform scaling, contributes stabilizingly).
%    - Bm, Bl positive mismatch is forbidden by physics: it creates net
%      positive friction (destabilizing) on motor side and overcompensates
%      load damping (RHP pole). Set to 0 (exact) or negative (under).
%  Ks is exempt (well-known from spring calibration).
%  ============================================================
function id_comp = apply_comp_mismatch(id, cfg)
    mp = cfg.comp_mismatch_pct;     % struct
    n_v = length(id.Jl);

    % Scalars for Jm, Bm, Bl
    fJm = 1 + mp.Jm/100;
    fBm = 1 + mp.Bm/100;
    fBl = 1 + mp.Bl/100;

    % Jl can be scalar (uniform across vertices) or vector (per-vertex)
    if isscalar(mp.Jl)
        fJl = (1 + mp.Jl/100) * ones(1, n_v);
    else
        if length(mp.Jl) ~= n_v
            error(['cfg.comp_mismatch_pct.Jl must be scalar or length=%d ', ...
                   '(n_vertices). Got length=%d.'], n_v, length(mp.Jl));
        end
        fJl = 1 + mp.Jl(:).'/100;
    end

    % Safety check: warn if Bm or Bl is over-estimated
    if mp.Bm > 0
        warning(['Bm overestimation (Bm_pct=%.1f%%) creates ', ...
                 'destabilizing positive feedback. Use 0 or negative.'], ...
                mp.Bm);
    end
    if mp.Bl > 0
        warning(['Bl overestimation (Bl_pct=%.1f%%) overcompensates ', ...
                 'load damping (RHP pole). Use 0 or negative.'], ...
                mp.Bl);
    end

    id_comp = id;
    id_comp.Jm = fJm * id.Jm;
    id_comp.Bm = fBm * id.Bm;
    id_comp.Jl = fJl .* id.Jl(:).';   % element-wise per-vertex
    id_comp.Bl = fBl * id.Bl;
    % id_comp.Ks left at id.Ks (spring stiffness considered well-known)

    fprintf('  id_comp.Jm = %.4e (id %.4e, x%.3f)\n', id_comp.Jm, id.Jm, fJm);
    fprintf('  id_comp.Bm = %.4e (id %.4e, x%.3f)\n', id_comp.Bm, id.Bm, fBm);
    fprintf('  id_comp.Jl per-vertex:\n');
    for vi = 1:n_v
        fprintf('     vertex %d (rho=%.3f): id_comp.Jl=%.4e (id %.4e, x%.3f, %+.0f%%)\n', ...
                vi, cfg.rho_vertices(vi), id_comp.Jl(vi), id.Jl(vi), ...
                fJl(vi), (fJl(vi)-1)*100);
    end
    if isscalar(mp.Bl)
        fprintf('  id_comp.Bl = %.4e (id %.4e, x%.3f)\n', ...
                id_comp.Bl(1), id.Bl(1), fBl);
    end
end


%% ============================================================
%  Implemented compensated plant H_meas
%
%  Algebraic formula matching the *implemented* plant when the comp
%  block uses id_comp parameters but the true FRF is what we measured
%  (G_m_data, G_l_data already reflect noise + true plant).
%
%  H_meas = G_taus / (1 - alpha_s_comp)
%
%  where alpha_s_comp uses id_comp (mismatched) instead of id_params.
%  H_meas != H_rec because the divisor uses different parameters.
%  ============================================================
function H_meas = compute_H_meas(G_m_data, G_l_data, id, id_comp, ...
                                 rho_vec, cfg)
    n = length(rho_vec);
    H_meas = cell(n, 1);
    s = 1i * cfg.freq_id(:).';
    for vi = 1:n
        G_m = G_m_data{vi};  G_l = G_l_data{vi};
        G_taus = id.Ks * (G_m - G_l);   % G_taus uses true Ks
        % alpha_s as it ACTUALLY runs in the bench loop:
        % comp block injects (Bm_comp, Jm_comp/Jl_comp, Jm_comp*Bl_comp/Jl_comp)
        Jl_v = id_comp.Jl(vi);  Bl_v = id_comp.Bl(vi);
        p1 = id_comp.Bm;
        p2 = id_comp.Jm / Jl_v;
        p3 = id_comp.Jm * Bl_v / Jl_v;
        alpha_s_comp = (1+p2)*G_taus + p1.*s.*G_m - p3.*s.*G_l;
        H_meas{vi} = G_taus ./ (1 - alpha_s_comp);
    end
end


%% ============================================================
%  Path A: multiplicative residual and W_Delta envelope
%
%  Delta_m^(i)(jw) = H_meas^(i)(jw)/H_rec^(i)(jw) - 1
%  W_Delta(jw)     = safety * max_i |Delta_m^(i)(jw)|
%
%  Robust stability criterion (small-gain theorem):
%      |W_Delta(jw) * T_r(jw)| < 1   for all w, all rho
%  ============================================================
function [Delta_m, W_Delta_v] = compute_W_Delta(H_rec, H_meas, cfg)
    n = length(H_rec);
    Nf = length(cfg.freq_id);
    Delta_m = cell(n, 1);
    Delta_mag = zeros(n, Nf);
    for vi = 1:n
        Delta_m{vi}      = H_meas{vi} ./ H_rec{vi} - 1;
        Delta_mag(vi, :) = abs(Delta_m{vi});
    end
    env = max(Delta_mag, [], 1);              % 1 x Nf, vertex-wise max
    W_Delta_v = cfg.WDelta_safety * env(:);   % column, Nf x 1
    fprintf('  max |Delta_m| across vertices and freq: %.3f\n', max(env));
    fprintf('  W_Delta DC value: %.3f, peak: %.3f\n', ...
            W_Delta_v(1), max(W_Delta_v));
end


%% ============================================================
%  JOINT Karimi LMI synthesis
%
%  Four weighted channels per (vertex, frequency):
%      |W_S|^2                                <= gamma^2 |Phi|^2  (sensitivity)
%      |W_u|^2 * (F_i_re^2 + F_i_im^2)        <= gamma^2 |Phi|^2  (effort, i=1,2,3)
%      |W_T|^2 * (T_re^2 + T_im^2)            <= gamma^2 |Phi|^2  (HF rolloff on T)
%      |W_Delta|^2 * (T_re^2 + T_im^2)        <= gamma^2 |Phi|^2  (Path A robust stab)
%
%  W_Delta is the Path A multiplicative-uncertainty envelope from
%  Delta_m = H_meas/H_rec - 1. The robust stability channel forces
%  |W_Delta * T_r| < 1 (small-gain) at all freq, all vertices.
%
%  Joint = single SDP, theta^(i) for each vertex, ONE shared gamma.
%  ============================================================
function [theta_mat, gamma_opt, gbreak] = ...
        karimi_synthesis_joint(H_data, G_m_data, G_l_data, id, ...
                               id_comp, W_Delta_v_full, cfg)

    n_v = cfg.n_vertices;

    % Subsample frequency points used by the LMI
    [~, idx] = min(abs(cfg.freq_id - cfg.freq_lmi.'), [], 1);
    idx = unique(idx(:)).';
    freq = cfg.freq_id(idx);
    s    = 1i * freq(:).';
    Nf   = length(freq);

    Dc = polyval(poly(-cfg.Dc_poles), s);
    W_S_v = weight_W_S(s, cfg.W_S);
    W_u_v = weight_W_u(s, cfg.W_u);
    W_T_v = weight_W_T(s, cfg.W_T);
    W_Delta_v = W_Delta_v_full(idx);

    % Per-vertex pre-computed LMI quantities (single-input Krob: tau_s only)
    pack = cell(n_v, 1);
    for vi = 1:n_v
        G_m = G_m_data{vi}(idx);
        G_l = G_l_data{vi}(idx);
        G_taus = id.Ks * (G_m - G_l);
        p2 = id.Jm/id.Jl(vi);
        p3 = id.Jm*id.Bl(vi)/id.Jl(vi);
        alpha_s = (1+p2)*G_taus + id.Bm.*s.*G_m - p3.*s.*G_l;

        b_phi = zeros(Nf, 3);
        b_phi(:,1) = G_taus ./ Dc;
        b_phi(:,2) = s    .* G_taus ./ Dc;
        b_phi(:,3) = s.^2 .* G_taus ./ Dc;
        a0_phi = (1 - alpha_s).';

        b_F1 = zeros(Nf, 3);
        b_F1(:,1) = 1    ./ Dc;
        b_F1(:,2) = s    ./ Dc;
        b_F1(:,3) = s.^2 ./ Dc;

        pack{vi} = struct( ...
            'a0_phi', a0_phi, 'b_phi', b_phi, ...
            'b_F1',   b_F1, ...
            'G_taus', G_taus, 'alpha_s', alpha_s);
    end

    % --- Build closed-loop A_cl basis (theta-affine decomposition) ---
    A_basis = build_Acl_basis(cfg, id, id_comp);

    % --- Initial theta: lead controller, shrink until Hurwitz ---
    % Plant + Calanca compensation alone has 3 marginal eigenvalues
    % (rigid-body + motor-side integrator created by inertia cancellation).
    % Krob feedback is REQUIRED for closed-loop Hurwitz.
    %
    % Strategy: start from initial_theta() (lead-lag, omega_c). If unstable,
    % shrink theta toward zero (effectively reducing controller gain) until
    % Hurwitz is achieved at every synthesis vertex.
    init_t = initial_theta(cfg, id);
    theta_c = repmat(init_t, 1, n_v);

    if cfg.pk.use_init_zero
        theta_c = zeros(3, n_v);
        fprintf('  PK init: theta = 0 (Krob disabled, EXPECT INFEASIBLE)\n');
    else
        % Search for stabilizing initial controller via uniform shrink.
        scale = 1.0;
        n_shrink_max = 12;
        shrink_factor = 0.7;
        for k = 0:n_shrink_max
            [is_stable_init, max_re_init, ~] = check_hurwitz(theta_c * scale, A_basis);
            if is_stable_init, break; end
            scale = scale * shrink_factor;
        end
        theta_c = theta_c * scale;

        % If still not stable, try sign-flipped (some signs of theta destabilize)
        if ~is_stable_init
            scale = 1.0;
            for k = 0:n_shrink_max
                [is_stable_init, max_re_init, ~] = check_hurwitz(-theta_c * scale, A_basis);
                if is_stable_init
                    theta_c = -theta_c * scale;
                    break;
                end
                scale = scale * shrink_factor;
            end
        end

        fprintf('  Initial theta: scaled by %.3e\n', scale);
        fprintf('  Initial Hurwitz check: max Re(eig) = %+.3e  (%s)\n', ...
                max_re_init, ternary(is_stable_init, 'STABLE', 'UNSTABLE'));
        if ~is_stable_init
            error(['Cannot find stabilizing initial theta. ', ...
                   'Try smaller omega_c, smaller mismatch, or different Dc_poles.']);
        end
    end

    % If using zero (debug only), check
    if cfg.pk.use_init_zero
        [is_stable_init, max_re_init, ~] = check_hurwitz(theta_c, A_basis);
        if ~is_stable_init
            error('Initial closed loop NOT Hurwitz; PK iteration cannot start.');
        end
    end

    % --- Initial P-step: solve common Lyapunov for theta=0 ---
    [P_lyap, eps_used] = solve_lyap_step(theta_c, A_basis, cfg);
    if isempty(P_lyap)
        error(['P-step infeasible at initial theta even with eps_lyap=%.1e. ', ...
               'Initial closed loop may be too marginal; try smaller mismatch ', ...
               'or relax cfg.pk.eps_retry.'], min(cfg.pk.eps_retry));
    end
    fprintf('  Initial P found:  cond(P) = %.2e,  trace(P) = %.2e,  eps_lyap=%.1e\n', ...
            cond(P_lyap), trace(P_lyap), eps_used);

    % Track best Hurwitz solution
    [gS_b, gu_b, gT_b, gRS_b] = eval_actual_joint(theta_c, pack, ...
        W_S_v, W_u_v, W_T_v, W_Delta_v);
    g_b = max([gS_b, gu_b, gT_b, gRS_b]);
    best = struct('theta', theta_c, 'g', g_b, 'gS', gS_b, 'gu', gu_b, ...
                  'gT', gT_b, 'gRS', gRS_b, 'P', P_lyap);
    fprintf('  Initial gamma (theta=0): gS=%.3f, gu=%.3f, gT=%.3f, gRS=%.3f -> g=%.3f\n', ...
            gS_b, gu_b, gT_b, gRS_b, g_b);

    % --- PK alternation outer loop ---
    fprintf('  PK alternation (max %d outer iters)\n', cfg.pk.n_outer);
    for pk_iter = 1:cfg.pk.n_outer
        % K-step: solve Karimi LMI with fixed P (Lyapunov constraint inside)
        [theta_new, gb_new, niter_K] = karimi_solve_phase( ...
            pack, theta_c, W_S_v, W_u_v, W_T_v, W_Delta_v, cfg, ...
            cfg.n_outer, P_lyap, A_basis);

        % Verify Hurwitz of theta_new (sanity)
        [is_stable, max_re, ~] = check_hurwitz(theta_new, A_basis);
        if ~is_stable
            fprintf('    PK iter %d: K-step produced UNSTABLE theta (max Re=%+.3e). Halting.\n', ...
                    pk_iter, max_re);
            break;
        end

        % P-step: refresh common P with new theta
        [P_new, eps_used_new] = solve_lyap_step(theta_new, A_basis, cfg);
        if isempty(P_new)
            fprintf('    PK iter %d: P-step infeasible. Halting.\n', pk_iter);
            break;
        end

        % Accept theta_new and P_new, log progress
        theta_c = theta_new;
        P_lyap  = P_new;

        if gb_new.g < best.g * 0.999
            best.theta = theta_new;
            best.g     = gb_new.g;
            best.gS    = gb_new.gS;  best.gu  = gb_new.gu;
            best.gT    = gb_new.gT;  best.gRS = gb_new.gRS;
            best.P     = P_new;
            tag = 'IMPROVED';
        else
            tag = 'no improve';
        end
        fprintf(['    PK iter %d: g=%.3f (gS=%.3f, gu=%.3f, gT=%.3f, gRS=%.3f), ' ...
                 'maxRe=%+.3e [%s, %d K-iters]\n'], ...
                pk_iter, gb_new.g, gb_new.gS, gb_new.gu, gb_new.gT, ...
                gb_new.gRS, max_re, tag, niter_K);
    end

    theta_mat = best.theta;
    gamma_opt = best.g;
    gbreak    = struct('g', best.g, 'gS', best.gS, 'gu', best.gu, ...
                       'gT', best.gT, 'gRS', best.gRS);
end


%% ============================================================
%  Karimi solve phase (shared engine for warmup and joint)
%
%  pack         : cell of per-vertex pre-computed data (1 cell = single
%                 vertex warmup, n_v cells = joint solve)
%  theta_c_init : 9 x size(pack) initial. If n_v columns mismatch pack,
%                 first column is replicated.
%  max_outer    : outer iteration cap (typically 5 for warmup, ~12 joint)
%  ============================================================
function [theta_best, gbest, niter] = karimi_solve_phase( ...
        pack, theta_c_init, W_S_v, W_u_v, W_T_v, W_Delta_v, cfg, max_outer, ...
        P_lyap, A_basis)

    if nargin < 9,  max_outer = cfg.n_outer; end
    if nargin < 10, P_lyap    = []; end
    if nargin < 11, A_basis   = []; end

    n_v = length(pack);

    % Resize theta_c if needed
    if size(theta_c_init, 2) ~= n_v
        theta_c = repmat(theta_c_init(:, 1), 1, n_v);
    else
        theta_c = theta_c_init;
    end

    % Initial actual gamma
    [gS0, gu0, gT0, gRS0] = eval_actual_joint(theta_c, pack, ...
        W_S_v, W_u_v, W_T_v, W_Delta_v);
    g0 = max([gS0, gu0, gT0, gRS0]);

    gbest = struct('g', g0, 'gS', gS0, 'gu', gu0, 'gT', gT0, 'gRS', gRS0);
    theta_best = theta_c;

    if n_v == 1
        tr = cfg.tr_init_frac * norm(theta_c);
    else
        tr = cfg.tr_init_frac * mean(vecnorm(theta_c, 2, 1));
    end

    niter = 0;
    for outer = 1:max_outer
        gamma_lo = 0.01 * gbest.g;
        gamma_hi = 1.05 * gbest.g;
        theta_iter = []; gamma_iter = [];

        for bi = 1:cfg.n_bisect
            gamma_try = (gamma_lo + gamma_hi) / 2;
            [theta_try, ok] = solve_lmi_yalmip_joint( ...
                theta_c, gamma_try, tr, pack, ...
                W_S_v, W_u_v, W_T_v, W_Delta_v, cfg, P_lyap, A_basis);
            if ok
                gamma_hi   = gamma_try;
                theta_iter = theta_try;
                gamma_iter = gamma_try;
            else
                gamma_lo = gamma_try;
            end
            if gamma_hi - gamma_lo < cfg.gamma_tol, break; end
        end

        if isempty(theta_iter)
            tr = tr * cfg.tr_shrink;
            if tr < cfg.tr_min, break; end
            continue;
        end

        [gS, gu, gT, gRS] = eval_actual_joint(theta_iter, pack, ...
            W_S_v, W_u_v, W_T_v, W_Delta_v);
        actual = max([gS, gu, gT, gRS]);
        niter = niter + 1;

        if n_v > 1
            fprintf(['    Iter %d: pred=%.3f, gS=%.3f, gu=%.3f, ' ...
                     'gT=%.3f, gRS=%.3f, TR=%.2e\n'], ...
                    outer, gamma_iter, gS, gu, gT, gRS, tr);
        end

        if actual < gbest.g * 0.999
            theta_c    = theta_iter;
            theta_best = theta_iter;
            gbest.g  = actual;
            gbest.gS = gS; gbest.gu = gu; gbest.gT = gT; gbest.gRS = gRS;
            if n_v == 1
                tr = min(tr * cfg.tr_grow, 3 * norm(theta_c));
            else
                tr = min(tr * cfg.tr_grow, 3 * mean(vecnorm(theta_c, 2, 1)));
            end
        else
            tr = tr * cfg.tr_shrink;
            if tr < cfg.tr_min, break; end
        end
    end
end


%% ============================================================
%  Initial theta (lead on F1, single-input Krob)
%  ============================================================
function theta = initial_theta(cfg, id)
    omega_c = cfg.init.omega_c;
    z1 = omega_c / 3; z2 = omega_c / 2;
    s_c = 1i * omega_c;
    Dc_c = prod(s_c + cfg.Dc_poles);
    K_unity = (s_c + z1) * (s_c + z2) / Dc_c;
    G0_c = id.Ks / (id.Jm * s_c^2);
    L_unity = abs(K_unity * G0_c);
    k_c = 1.0 / L_unity;
    theta = zeros(3, 1);              % single-input: F1 only
    theta(1) = k_c * z1 * z2;         % a0
    theta(2) = k_c * (z1 + z2);       % a1
    theta(3) = k_c;                    % a2
end


%% ============================================================
%  Weights
%  ============================================================
function W = weight_W_S(s, p)
    W = (s/p.M + p.omega_b) ./ (s + p.omega_b * p.eps);
end
function W = weight_W_u(s, p)
    W = (s + p.omega_b/p.M) ./ (p.eps*s + p.omega_b);
end
function W = weight_W_T(s, p)
    % High-pass on T: small at DC, large at HF (~1/eps).
    W = (s + p.omega_b/p.M) ./ (p.eps*s + p.omega_b);
end


%% ============================================================
%  Evaluate the actual (non-linearized) gammas across all vertices
%  ============================================================
function [gS, gu, gT, gRS] = eval_actual_joint(theta_mat, pack, ...
        W_S_v, W_u_v, W_T_v, W_Delta_v)
    n_v = length(pack);
    gS = 0; gu = 0; gT = 0; gRS = 0;
    for vi = 1:n_v
        P = pack{vi};
        th = theta_mat(:, vi);
        Phi = P.a0_phi + P.b_phi * th;        % Nf x 1
        S   = 1.0 ./ Phi;
        F1  = P.b_F1 * th;                    % single Krob channel
        T   = (P.b_phi * th) ./ Phi;          % T_r = K_eff/Phi
        gS  = max(gS, max(abs(W_S_v(:) .* S)));
        gu  = max(gu, max(abs(W_u_v(:) .* F1 .* S)));
        gT  = max(gT, max(abs(W_T_v(:) .* T)));
        gRS = max(gRS, max(abs(W_Delta_v(:) .* T)));   % small-gain on T_r
    end
end


%% ============================================================
%  Joint LMI solve (YALMIP). One shared scalar gamma, n_v thetas.
%  ============================================================
function [theta_opt, ok] = solve_lmi_yalmip_joint( ...
        theta_c_mat, gamma, tr, pack, W_S_v, W_u_v, W_T_v, W_Delta_v, ...
        cfg, P_lyap, A_basis)
    % P_lyap, A_basis: optional. If both provided and non-empty,
    % a Lyapunov-based Hurwitz constraint is added per vertex (theta-affine
    % since P_lyap is given/fixed in this LMI).

    if nargin < 10, P_lyap   = []; end
    if nargin < 11, A_basis  = []; end

    n_v = length(pack);
    Nf  = size(pack{1}.b_phi, 1);

    theta_var = sdpvar(3, n_v, 'full');    % single-input Krob: 3-dim theta
    constraints = [];

    g2 = gamma^2;  % numeric scalar during bisection

    for vi = 1:n_v
        P = pack{vi};
        theta_c = theta_c_mat(:, vi);
        Phi_c = P.a0_phi + P.b_phi * theta_c;   % Nf x 1

        for k = 1:Nf
            % Phi(theta) split into real/imag parts (linear in theta)
            Phi_re = real(P.a0_phi(k)) + real(P.b_phi(k,:)) * theta_var(:, vi);
            Phi_im = imag(P.a0_phi(k)) + imag(P.b_phi(k,:)) * theta_var(:, vi);
            Pcr = real(Phi_c(k));  Pci = imag(Phi_c(k));
            Pc_mag2 = Pcr^2 + Pci^2;
            Phi_lower = 2*(Pcr*Phi_re + Pci*Phi_im) - Pc_mag2;  % linear in theta

            % g2 * Phi_lower (RHS for all channels at this freq)
            rhs = g2 * Phi_lower;

            % --- Sensitivity: |W_S|^2 <= rhs (linear in theta) ---
            WS_mag2 = abs(W_S_v(k))^2;
            constraints = [constraints, WS_mag2 <= rhs]; %#ok<AGROW>

            % --- Effort: |W_u|^2 (F1_re^2 + F1_im^2) <= rhs ---
            % Schur complement form (LMI, MOSEK-friendly).
            % Single-input Krob: only F1 channel.
            Wu_amp = sqrt(abs(W_u_v(k))^2);
            F_re = real(P.b_F1(k,:)) * theta_var(:, vi);
            F_im = imag(P.b_F1(k,:)) * theta_var(:, vi);
            M_u = [ rhs,            Wu_amp*F_re,    Wu_amp*F_im;
                    Wu_amp*F_re,    1,              0;
                    Wu_amp*F_im,    0,              1 ];
            constraints = [constraints, M_u >= 0]; %#ok<AGROW>

            % --- Complementary T: |W_T|^2 (T_re^2 + T_im^2) <= rhs (Schur) ---
            % T_num = K_eff = b_phi * theta (no constant offset)
            T_re = real(P.b_phi(k,:)) * theta_var(:, vi);
            T_im = imag(P.b_phi(k,:)) * theta_var(:, vi);
            WT_amp = sqrt(abs(W_T_v(k))^2);
            M_T = [ rhs,            WT_amp*T_re,    WT_amp*T_im;
                    WT_amp*T_re,    1,              0;
                    WT_amp*T_im,    0,              1 ];
            constraints = [constraints, M_T >= 0]; %#ok<AGROW>

            % --- Robust stability: |W_Delta|^2 |T|^2 <= rhs (Schur) ---
            WD_amp = sqrt(abs(W_Delta_v(k))^2);
            M_RS = [ rhs,            WD_amp*T_re,    WD_amp*T_im;
                     WD_amp*T_re,    1,              0;
                     WD_amp*T_im,    0,              1 ];
            constraints = [constraints, M_RS >= 0]; %#ok<AGROW>
        end

        % Trust region per vertex (Lorentz cone, MOSEK supports this)
        if tr > 0
            constraints = [constraints, ...
                norm(theta_var(:, vi) - theta_c, 2) <= tr]; %#ok<AGROW>
        end

        % --- Lyapunov-based Hurwitz constraint (P fixed in this LMI) ---
        % A_cl^(j)(theta) = A0^(j) + a0*M0 + a1*M1 + a2*M2  (affine in theta)
        % Constraint:  A_cl^(j)' P + P A_cl^(j) <= -eps I
        % Since P is given, the LHS is affine in theta_var, hence LMI.
        % NOTE: We use a small eps (1e-9) here because the P-step already
        % provided a Hurwitz margin via cfg.pk.eps_retry. The K-step only
        % needs to PRESERVE feasibility, not strengthen it.
        if ~isempty(P_lyap) && ~isempty(A_basis)
            B = A_basis{vi};
            n_x = size(B.A0, 1);
            % Constant part:  L0 = A0' P + P A0
            L0 = B.A0.' * P_lyap + P_lyap * B.A0;
            % theta-affine parts:  Ni = Mi' P + P Mi    (constant matrices)
            N0 = B.M0.' * P_lyap + P_lyap * B.M0;
            N1 = B.M1.' * P_lyap + P_lyap * B.M1;
            N2 = B.M2.' * P_lyap + P_lyap * B.M2;
            L_total = L0 + theta_var(1, vi)*N0 + theta_var(2, vi)*N1 ...
                        + theta_var(3, vi)*N2;
            constraints = [constraints, ...
                L_total <= -1e-9 * eye(n_x)]; %#ok<AGROW>
        end
    end

    % Tikhonov regularization (small, just to make problem strictly convex)
    % objective = 0;%1e-9 * sum(sum(theta_var .* theta_var));
   
    sim_pen = 0;
for vi = 1:n_v-1
    diff_v = theta_var(:, vi+1) - theta_var(:, vi);
    sim_pen = sim_pen + diff_v' * diff_v;
end
objective = cfg.theta_sim_lambda * sim_pen;
    options = sdpsettings('solver', cfg.solver, 'verbose', 0);
    diagnostics = optimize(constraints, objective, options);

    if diagnostics.problem == 0 || diagnostics.problem == 4
        theta_opt = value(theta_var);
        ok = ~any(isnan(theta_opt(:)));
    else
        theta_opt = [];
        ok = false;
    end
end


%% ============================================================
%  Barycentric LPV interpolation:  theta(rho) = sum_i alpha_i(rho) theta^(i)
%
%  For rho between two adjacent vertices rho_lo, rho_hi:
%     alpha_hi = (rho - rho_lo)/(rho_hi - rho_lo),   alpha_lo = 1-alpha_hi.
%  Outside the vertex range -> clipped to nearest vertex (no extrapolation).
%  ============================================================
function theta = theta_at_rho(rho, krob_per_vertex)
    n_v = length(krob_per_vertex);
    rho_vec = zeros(n_v, 1);
    for vi = 1:n_v, rho_vec(vi) = krob_per_vertex{vi}.rho; end
    [rho_sorted, perm] = sort(rho_vec);

    if rho <= rho_sorted(1)
        theta = krob_per_vertex{perm(1)}.theta;
        return;
    elseif rho >= rho_sorted(end)
        theta = krob_per_vertex{perm(end)}.theta;
        return;
    end

    % find adjacent vertex pair
    for j = 1:(n_v-1)
        if rho >= rho_sorted(j) && rho <= rho_sorted(j+1)
            rho_lo = rho_sorted(j);   rho_hi = rho_sorted(j+1);
            theta_lo = krob_per_vertex{perm(j)}.theta;
            theta_hi = krob_per_vertex{perm(j+1)}.theta;
            alpha_hi = (rho - rho_lo) / (rho_hi - rho_lo);
            alpha_lo = 1 - alpha_hi;
            theta    = alpha_lo * theta_lo + alpha_hi * theta_hi;
            return;
        end
    end
    theta = krob_per_vertex{perm(end)}.theta;
end


%% ============================================================
%  Held-out validation
%
%  Uses id (true ID) to interpolate Jl_true,Bl_true at held-out rho,
%  and id_comp (mismatched compensation) interpolated similarly.
%  alpha_s is computed with id_comp -- this is what runs on the bench.
%  ============================================================
function ho = validate_heldout(krob_per_vertex, id, id_comp, cfg)
    if isempty(cfg.rho_heldout)
        ho = struct([]);
        return;
    end
    rho_ho = cfg.rho_heldout;
    n_h    = length(rho_ho);

    % FRF at held-out vertices (true plant)
    [G_m_ho, G_l_ho] = generate_frf_data(rho_ho, cfg);

    % Interpolate ID load params at held-out rho (no re-ID at runtime)
    Jl_ho_true = interp1(cfg.rho_vertices, id.Jl, rho_ho, 'linear', 'extrap');
    Bl_ho_true = interp1(cfg.rho_vertices, id.Bl, rho_ho, 'linear', 'extrap');
    Jl_ho_comp = interp1(cfg.rho_vertices, id_comp.Jl, rho_ho, 'linear', 'extrap');
    Bl_ho_comp = interp1(cfg.rho_vertices, id_comp.Bl, rho_ho, 'linear', 'extrap');

    % Build response data per held-out
    s    = 1i * cfg.freq_id(:).';
    Dc   = polyval(poly(-cfg.Dc_poles), s);

    W_S_v = weight_W_S(s, cfg.W_S);
    W_u_v = weight_W_u(s, cfg.W_u);
    W_T_v = weight_W_T(s, cfg.W_T);

    ho = struct();
    ho.rho      = rho_ho;
    ho.S        = cell(n_h, 1);
    ho.T        = cell(n_h, 1);
    ho.Gn_obt   = cell(n_h, 1);
    ho.Gn_comp  = cell(n_h, 1);
    ho.theta    = zeros(3, n_h);
    ho.gamma_S  = zeros(n_h, 1);
    ho.gamma_u  = zeros(n_h, 1);
    ho.gamma_T  = zeros(n_h, 1);
    ho.Jl       = Jl_ho_true;
    ho.Bl       = Bl_ho_true;

    fprintf('  Held-out vertices: %s\n', mat2str(rho_ho));
    for hi = 1:n_h
        rho = rho_ho(hi);
        theta = theta_at_rho(rho, krob_per_vertex);
        ho.theta(:, hi) = theta;

        G_m = G_m_ho{hi};  G_l = G_l_ho{hi};
        G_taus = id.Ks * (G_m - G_l);
        % alpha_s as it actually runs on the bench (uses id_comp)
        p2c = id_comp.Jm/Jl_ho_comp(hi);
        p3c = id_comp.Jm*Bl_ho_comp(hi)/Jl_ho_comp(hi);
        alpha_s_comp = (1+p2c)*G_taus + id_comp.Bm.*s.*G_m - p3c.*s.*G_l;

        N1 = theta(1) + theta(2)*s + theta(3)*s.^2;
        F1 = N1 ./ Dc;
        K_eff = F1 .* G_taus;                     % single-input Krob
        Phi   = (1-alpha_s_comp) + K_eff;

        S       = 1.0 ./ Phi;
        T       = K_eff ./ Phi;
        Gn_obt  = G_taus ./ Phi;
        Gn_comp = G_taus ./ (1 - alpha_s_comp);

        ho.S{hi}       = S;
        ho.T{hi}       = T;
        ho.Gn_obt{hi}  = Gn_obt;
        ho.Gn_comp{hi} = Gn_comp;

        % Frequency-resolved violation tracking (single-input Krob)
        WS_S  = abs(W_S_v(:) .* S(:));
        WS_u  = abs(W_u_v(:) .* F1(:) .* S(:));
        WS_T  = abs(W_T_v(:) .* T(:));

        [gS_val, kS] = max(WS_S);
        [gu_val, ku] = max(WS_u);
        [gT_val, kT] = max(WS_T);

        ho.gamma_S(hi) = gS_val;
        ho.gamma_u(hi) = gu_val;
        ho.gamma_T(hi) = gT_val;

        fprintf('    rho=%.3f:\n', rho);
        fprintf('      gS=%.3f at w=%.2f rad/s   (|S|=%.3e, |W_S|=%.3e)\n', ...
                gS_val, cfg.freq_id(kS), abs(S(kS)), abs(W_S_v(kS)));
        fprintf('      gu=%.3f at w=%.2f rad/s   (|F1|=%.3e, |S|=%.3e)\n', ...
                gu_val, cfg.freq_id(ku), abs(F1(ku)), abs(S(ku)));
        fprintf('      gT=%.3f at w=%.2f rad/s   (|T|=%.3e, |W_T|=%.3e)\n', ...
                gT_val, cfg.freq_id(kT), abs(T(kT)), abs(W_T_v(kT)));
        fprintf('      max|S|=%.3e at w=%.2f, max|T|=%.3e at w=%.2f\n', ...
                max(abs(S)), cfg.freq_id(find(abs(S)==max(abs(S)),1)), ...
                max(abs(T)), cfg.freq_id(find(abs(T)==max(abs(T)),1)));
    end
end


%% ============================================================
%  Diagnostic plots: 4 x 4 layout
%    Row 1: |S|, ang(S), |T|, ang(T)
%    Row 2: |F1|, |Gn comp vs +Krob|, |L_r|, |Krob_eff|
%    Row 3: |Gn| ideal/comp/+Krob, ang(Gn), |W_S S|, |W_T T|
%    Row 4 (HELD-OUT): |S|_ho, |Gn|_ho, |E|_ho, gamma certificate bars
%  ============================================================
function plot_results(krob_per_vertex, H_rec, H_meas, Delta_m, W_Delta_v, ...
                      G_m_data, G_l_data, id, ho, gbreak, cfg)

    fig = figure('Position', [50 50 1700 1200]);
    freq = cfg.freq_id;
    s = 1i * freq(:).';
    Dc = polyval(poly(-cfg.Dc_poles), s);
    W_S_v = weight_W_S(s, cfg.W_S);
    W_u_v = weight_W_u(s, cfg.W_u);
    W_T_v = weight_W_T(s, cfg.W_T);
    % W_Delta_v is already on the full ID grid (column vector, Nf x 1)

    % Floor for log-scale plotting (avoid -Inf in log10 from near-zero magnitudes)
    LOG_FLOOR = 1e-10;

    colors    = {[0 0.4470 0.7410], [0.8500 0.3250 0.0980], [0.4660 0.6740 0.1880]};
    ho_colors = {[0.4940 0.1840 0.5560], [0.9290 0.6940 0.1250]};

    n_v = cfg.n_vertices;
    S_arr = cell(n_v,1); T_arr = cell(n_v,1);
    F1_arr = cell(n_v,1);
    Krob_eff_arr = cell(n_v,1);
    Gn_obt_arr = cell(n_v,1); Gn_comp_arr = cell(n_v,1);

    for vi = 1:n_v
        theta = krob_per_vertex{vi}.theta;
        G_m = G_m_data{vi};  G_l = G_l_data{vi};
        G_taus = id.Ks * (G_m - G_l);
        p2 = id.Jm/id.Jl(vi);
        p3 = id.Jm*id.Bl(vi)/id.Jl(vi);
        alpha_s = (1+p2)*G_taus + id.Bm.*s.*G_m - p3.*s.*G_l;

        N1 = theta(1) + theta(2)*s + theta(3)*s.^2;
        F1 = N1 ./ Dc;
        K_eff   = F1 .* G_taus;                   % single-input Krob
        Phi     = (1-alpha_s) + K_eff;

        S = 1.0 ./ Phi;
        T = K_eff ./ Phi;
        S_arr{vi} = S;  T_arr{vi} = T;
        F1_arr{vi} = F1;
        Krob_eff_arr{vi} = K_eff;
        Gn_obt_arr{vi}  = G_taus ./ Phi;
        Gn_comp_arr{vi} = G_taus ./ (1 - alpha_s);
    end

    %% Row 1
    subplot(4,4,1); hold on; grid on;
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        semilogx(freq, 20*log10(abs(S_arr{vi})), 'Color', colors{vi}, 'LineWidth', 1.3, ...
                 'DisplayName', sprintf('\\rho=%.2f', rho));
    end
    set(gca,'XScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('|S| [dB]');
    title('Sensitivity'); legend('Location','best','FontSize',7);

    subplot(4,4,2); hold on; grid on;
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        semilogx(freq, unwrap(angle(S_arr{vi}))*180/pi, 'Color', colors{vi}, 'LineWidth', 1.3, ...
                 'DisplayName', sprintf('\\rho=%.2f', rho));
    end
    set(gca,'XScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('\angle S [deg]');
    title('Sensitivity phase'); legend('Location','best','FontSize',7);

    subplot(4,4,3); hold on; grid on;
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        semilogx(freq, 20*log10(abs(T_arr{vi})), 'Color', colors{vi}, 'LineWidth', 1.3, ...
                 'DisplayName', sprintf('\\rho=%.2f', rho));
    end
    set(gca,'XScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('|T| [dB]');
    title('Complementary T'); legend('Location','best','FontSize',7);

    subplot(4,4,4); hold on; grid on;
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        semilogx(freq, unwrap(angle(T_arr{vi}))*180/pi, 'Color', colors{vi}, 'LineWidth', 1.3, ...
                 'DisplayName', sprintf('\\rho=%.2f', rho));
    end
    set(gca,'XScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('\angle T [deg]');
    title('T phase'); legend('Location','best','FontSize',7);

    %% Row 2
    subplot(4,4,5); hold on; grid on;
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        loglog(freq, max(abs(F1_arr{vi}), LOG_FLOOR), 'Color', colors{vi}, 'LineWidth', 1.3, ...
               'DisplayName', sprintf('\\rho=%.2f', rho));
    end
    set(gca,'XScale','log','YScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('|F_1|');
    title('F_1 (\tau_s feedback)'); legend('Location','best','FontSize',7);

    % --- Subplot 6: |G_n^{+Krob}| vs |G_n^{comp-only}| (Krob lift) ---
    subplot(4,4,6); hold on; grid on;
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        loglog(freq, abs(Gn_comp_arr{vi}), '--', 'Color', colors{vi}, 'LineWidth', 1.0, ...
               'DisplayName', sprintf('comp \\rho=%.2f', rho));
        loglog(freq, abs(Gn_obt_arr{vi}), '-', 'Color', colors{vi}, 'LineWidth', 1.5, ...
               'DisplayName', sprintf('+Krob \\rho=%.2f', rho));
    end
    set(gca,'XScale','log','YScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('|G_n|');
    title('Closed-loop u\rightarrow\tau_s   (--comp,  - +Krob)');
    legend('Location','best','FontSize',5);

    % --- Subplot 7: open-loop |L_r| = |K_eff / (1-alpha_s)|  (Krob loop) ---
    subplot(4,4,7); hold on; grid on;
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        G_m = G_m_data{vi};  G_l = G_l_data{vi};
        G_taus_v = id.Ks * (G_m - G_l);
        p2 = id.Jm/id.Jl(vi);
        p3 = id.Jm*id.Bl(vi)/id.Jl(vi);
        alpha_s_v = (1+p2)*G_taus_v + id.Bm.*s.*G_m - p3.*s.*G_l;
        L = Krob_eff_arr{vi} ./ (1 - alpha_s_v);
        loglog(freq, max(abs(L), LOG_FLOOR), 'Color', colors{vi}, 'LineWidth', 1.3, ...
               'DisplayName', sprintf('\\rho=%.2f', rho));
    end
    yline(1, 'r:', '|L|=1', 'LineWidth', 1.0, 'HandleVisibility','off');
    set(gca,'XScale','log','YScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('|L_r|');
    title('Krob loop |L_r| = |K_{eff}/(1-\alpha_s)|'); legend('Location','best','FontSize',7);

    subplot(4,4,8); hold on; grid on;
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        loglog(freq, max(abs(Krob_eff_arr{vi}), LOG_FLOOR), 'Color', colors{vi}, 'LineWidth', 1.3, ...
               'DisplayName', sprintf('\\rho=%.2f', rho));
    end
    set(gca,'XScale','log','YScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('|K_{rob,eff}|');
    title('Total Krob feedback'); legend('Location','best','FontSize',7);

    %% Row 3
    % --- Subplot 9: H_rec vs H_meas (Path A residual mismatch source) ---
    subplot(4,4,9); hold on; grid on;
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        loglog(freq, abs(H_rec{vi}), '--', 'Color', colors{vi}, 'LineWidth', 1.0, ...
               'DisplayName', sprintf('H_{rec} \\rho=%.2f', rho));
        loglog(freq, abs(H_meas{vi}), '-', 'Color', colors{vi}, 'LineWidth', 1.5, ...
               'DisplayName', sprintf('H_{meas} \\rho=%.2f', rho));
    end
    set(gca,'XScale','log','YScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('|H|');
    title('H_{rec} (cfg) vs H_{meas} (id_{comp})');
    legend('Location','best','FontSize',5);

    % --- Subplot 10: |Delta_m| per vertex + |W_Delta| envelope ---
    subplot(4,4,10); hold on; grid on;
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        loglog(freq, max(abs(Delta_m{vi}), LOG_FLOOR), 'Color', colors{vi}, 'LineWidth', 1.0, ...
               'DisplayName', sprintf('|\\Delta_m| \\rho=%.2f', rho));
    end
    loglog(freq, W_Delta_v, 'k-', 'LineWidth', 2.0, ...
           'DisplayName', 'W_{\Delta} envelope');
    set(gca,'XScale','log','YScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('|\Delta_m|, W_\Delta');
    title('Multiplicative residual + envelope');
    legend('Location','best','FontSize',6);

    % --- Subplot 11: |W_S * S| (sensitivity certificate) ---
    subplot(4,4,11); hold on; grid on;
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        semilogx(freq, 20*log10(abs(W_S_v(:).*S_arr{vi}(:))), 'Color', colors{vi}, 'LineWidth', 1.3, ...
                 'DisplayName', sprintf('\\rho=%.2f', rho));
    end
    yl = ylim;
    plot([freq(1) freq(end)], [0 0], 'r:', 'LineWidth', 1, 'HandleVisibility','off');
    ylim(yl);
    set(gca,'XScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('|W_S \cdot S| [dB]');
    title('Weighted sens. (target < 0 dB)'); legend('Location','best','FontSize',7);

    % --- Subplot 12: |W_Delta * T| (robust stability margin, must be < 0 dB) ---
    subplot(4,4,12); hold on; grid on;
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        semilogx(freq, 20*log10(max(abs(W_Delta_v(:).*T_arr{vi}(:)), LOG_FLOOR)), ...
                 'Color', colors{vi}, 'LineWidth', 1.3, ...
                 'DisplayName', sprintf('\\rho=%.2f', rho));
    end
    yl = ylim;
    plot([freq(1) freq(end)], [0 0], 'r:', 'LineWidth', 1.5, 'HandleVisibility','off');
    ylim(yl);
    set(gca,'XScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('|W_\Delta \cdot T_r| [dB]');
    title('Robust stability margin (must be < 0 dB)');
    legend('Location','best','FontSize',7);

    %% Row 4 — HELD-OUT VALIDATION
    subplot(4,4,13); hold on; grid on;
    % Faded vertex curves for reference
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        semilogx(freq, 20*log10(abs(S_arr{vi})), ':', 'Color', [colors{vi} 0.4], ...
                 'LineWidth', 0.8, 'HandleVisibility','off');
    end
    if ~isempty(ho)
        for hi = 1:length(ho.rho)
            rho = ho.rho(hi);
            semilogx(freq, 20*log10(abs(ho.S{hi})), 'Color', ho_colors{min(hi,2)}, ...
                     'LineWidth', 1.6, 'DisplayName', sprintf('held-out \\rho=%.3f', rho));
        end
    end
    set(gca,'XScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('|S| [dB]');
    title('Held-out |S(j\omega)|'); legend('Location','best','FontSize',7);

    subplot(4,4,14); hold on; grid on;
    if ~isempty(ho)
        for hi = 1:length(ho.rho)
            rho = ho.rho(hi);
            loglog(freq, abs(ho.Gn_comp{hi}), '--', 'Color', ho_colors{min(hi,2)}, ...
                   'LineWidth', 1.0, 'DisplayName', sprintf('comp only \\rho=%.3f', rho));
            loglog(freq, abs(ho.Gn_obt{hi}), '-', 'Color', ho_colors{min(hi,2)}, ...
                   'LineWidth', 1.6, 'DisplayName', sprintf('+Krob \\rho=%.3f', rho));
        end
    end
    set(gca,'XScale','log','YScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('|G_n|');
    title('Held-out closed-loop |G_n|'); legend('Location','southwest','FontSize',6);

    subplot(4,4,15); hold on; grid on;
    for vi = 1:n_v
        semilogx(freq, 20*log10(abs(T_arr{vi})), ':', 'Color', [colors{vi} 0.4], ...
                 'LineWidth', 0.8, 'HandleVisibility','off');
    end
    if ~isempty(ho)
        for hi = 1:length(ho.rho)
            rho = ho.rho(hi);
            semilogx(freq, 20*log10(abs(ho.T{hi})), 'Color', ho_colors{min(hi,2)}, ...
                     'LineWidth', 1.6, 'DisplayName', sprintf('held-out \\rho=%.3f', rho));
        end
    end
    set(gca,'XScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('|T| [dB]');
    title('Held-out complementary |T|'); legend('Location','best','FontSize',7);

    subplot(4,4,16); hold on; grid on;
    cats = {};
    vals = [];
    cols = {};
    cats{end+1} = 'train';   vals(end+1) = gbreak.gS;  cols{end+1} = [0.2 0.5 0.8];
    cats{end+1} = 'train';   vals(end+1) = gbreak.gu;  cols{end+1} = [0.2 0.5 0.8];
    cats{end+1} = 'train';   vals(end+1) = gbreak.gT;  cols{end+1} = [0.2 0.5 0.8];
    cats{end+1} = 'train';   vals(end+1) = gbreak.gRS; cols{end+1} = [0.85 0.3 0.3];
    if ~isempty(ho)
        for hi = 1:length(ho.rho)
            cats{end+1} = sprintf('ho %.3f', ho.rho(hi)); %#ok<AGROW>
            vals(end+1) = ho.gamma_S(hi); %#ok<AGROW>
            cols{end+1} = ho_colors{min(hi,2)}; %#ok<AGROW>
            cats{end+1} = sprintf('ho %.3f', ho.rho(hi)); %#ok<AGROW>
            vals(end+1) = ho.gamma_u(hi); %#ok<AGROW>
            cols{end+1} = ho_colors{min(hi,2)}; %#ok<AGROW>
            cats{end+1} = sprintf('ho %.3f', ho.rho(hi)); %#ok<AGROW>
            vals(end+1) = ho.gamma_T(hi); %#ok<AGROW>
            cols{end+1} = ho_colors{min(hi,2)}; %#ok<AGROW>
        end
    end
    n_bar = length(vals);
    b = bar(1:n_bar, vals, 0.7, 'FaceColor','flat', 'EdgeColor','k');
    b.CData = vertcat(cols{:});
    set(gca, 'XTick', 1:n_bar);
    % training row has 4 entries (gS, gu, gT, gRS), held-out rows have 3
    train_n = 4;
    chs_train = {'\gamma_S','\gamma_u','\gamma_T','\gamma_{RS}'};
    chs_ho    = {'\gamma_S','\gamma_u','\gamma_T'};
    lab = cell(1, n_bar);
    for k = 1:n_bar
        if k <= train_n
            ch = chs_train{k};
            if k == 1, lab{k} = sprintf('%s\n%s', cats{k}, ch);
            else, lab{k} = ch;
            end
        else
            ho_idx = mod(k - train_n - 1, 3) + 1;
            ch = chs_ho{ho_idx};
            if ho_idx == 1, lab{k} = sprintf('%s\n%s', cats{k}, ch);
            else, lab{k} = ch;
            end
        end
    end
    set(gca, 'XTickLabel', lab); xtickangle(0);
    ylabel('\gamma'); title('Certificate values (red bar: \gamma_{RS} must be < 1)');
    yline(1.0, 'r-', '\gamma_{RS} < 1 (RS pass)', 'LineWidth', 1.2);
    yline(gbreak.g, 'b--', 'training \gamma', 'LineWidth', 1.0);

    mp_disp = cfg.comp_mismatch_pct;
    if isscalar(mp_disp.Jl)
        Jl_str = sprintf('%+.0f%%', mp_disp.Jl);
    else
        Jl_str = sprintf('[%s]%%', strjoin(arrayfun(@(x) sprintf('%+.0f', x), ...
                                                     mp_disp.Jl, 'UniformOutput', false), ','));
    end
    sgtitle({'Joint LPV Karimi-Krob synthesis (krob3, Path A)', ...
             sprintf(['Synthesis vertices: %s   Held-out: %s   ' ...
                      'Mismatch: Jm=%+.0f%%, Bm=%+.0f%%, Jl=%s, Bl=%+.0f%%'], ...
                     mat2str(cfg.rho_vertices), mat2str(cfg.rho_heldout), ...
                     mp_disp.Jm, mp_disp.Bm, Jl_str, mp_disp.Bl)}, ...
            'FontSize', 12, 'FontWeight', 'bold');

    set(fig, 'PaperPositionMode', 'auto');
    print(fig, 'krob_results.png', '-dpng', '-r100');
    fprintf('  Saved krob_results.png (4x4 diagnostic incl. held-out)\n');

    diag_names = { ...
        '01_sensitivity_magnitude', ...
        '02_sensitivity_phase', ...
        '03_complementary_T_magnitude', ...
        '04_complementary_T_phase', ...
        '05_F1_taus_feedback', ...
        '06_Gn_comp_vs_plusKrob', ...
        '07_Krob_loop_magnitude', ...
        '08_total_Krob_feedback', ...
        '09_Hrec_vs_Hmeas', ...
        '10_Delta_m_and_WDelta', ...
        '11_weighted_sensitivity', ...
        '12_robust_stability_margin', ...
        '13_heldout_S_magnitude', ...
        '14_heldout_Gn_magnitude', ...
        '15_heldout_T_magnitude', ...
        '16_certificate_values'};
    save_subplot_exports(fig, 'krob_results_subplots', diag_names);

    % ---- Compact Gn comparison figure (kept for compatibility) ----
    fig2 = figure('Position', [100 100 1100 700]);
    subplot(2,1,1); hold on; grid on;
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        loglog(freq, abs(Gn_comp_arr{vi}), '--', 'Color', colors{vi}, 'LineWidth', 1.2, ...
               'DisplayName', sprintf('comp only, \\rho=%.2f', rho));
        loglog(freq, abs(Gn_obt_arr{vi}), '-', 'Color', colors{vi}, 'LineWidth', 2, ...
               'DisplayName', sprintf('+Krob, \\rho=%.2f', rho));
    end
    if ~isempty(ho)
        for hi = 1:length(ho.rho)
            rho = ho.rho(hi);
            loglog(freq, abs(ho.Gn_obt{hi}), '-', 'Color', ho_colors{min(hi,2)}, ...
                   'LineWidth', 2, 'DisplayName', sprintf('held-out +Krob, \\rho=%.3f', rho));
        end
    end
    set(gca,'XScale','log','YScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('|G_n|');
    title('Magnitude'); legend('Location','southwest','FontSize',7);

    subplot(2,1,2); hold on; grid on;
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        semilogx(freq, unwrap(angle(Gn_comp_arr{vi}))*180/pi, '--', ...
                 'Color', colors{vi}, 'LineWidth', 1.2, ...
                 'DisplayName', sprintf('comp only, \\rho=%.2f', rho));
        semilogx(freq, unwrap(angle(Gn_obt_arr{vi}))*180/pi, '-', ...
                 'Color', colors{vi}, 'LineWidth', 2, ...
                 'DisplayName', sprintf('+Krob, \\rho=%.2f', rho));
    end
    set(gca,'XScale','log'); xlim([freq(1) freq(end)]);
    xlabel('\omega [rad/s]'); ylabel('\angle G_n [deg]');
    title('Phase'); legend('Location','best','FontSize',7);
    sgtitle('G_n: comp-only vs +Krob (Path A: no ideal-tracking claim)', ...
            'FontSize', 12, 'FontWeight', 'bold');
    set(fig2, 'PaperPositionMode', 'auto');
    print(fig2, 'krob_Gn_comparison.png', '-dpng', '-r100');
    fprintf('  Saved krob_Gn_comparison.png\n');

    compact_names = {'01_Gn_magnitude', '02_Gn_phase'};
    save_subplot_exports(fig2, 'krob_Gn_subplots', compact_names);
end


function save_subplot_exports(fig_handle, out_dir, file_names)
    if ~exist(out_dir, 'dir')
        mkdir(out_dir);
    end

    ax = findall(fig_handle, 'Type', 'axes');
    if isempty(ax)
        fprintf('  No subplot axes found for export: %s\n', out_dir);
        return;
    end

    pos = zeros(numel(ax), 4);
    for k = 1:numel(ax)
        pos(k, :) = get(ax(k), 'Position');
    end
    [~, order] = sortrows([-pos(:,2), pos(:,1)]);
    ax = ax(order);

    n_save = min(numel(ax), numel(file_names));
    for k = 1:n_save
        fname = fullfile(out_dir, [file_names{k}, '.png']);
        exportgraphics(ax(k), fname, 'Resolution', 300);
    end

    if numel(ax) ~= numel(file_names)
        fprintf(['  Warning: subplot export count mismatch for %s ' ...
                 '(axes=%d, names=%d). Exported %d files.\n'], ...
                out_dir, numel(ax), numel(file_names), n_save);
    else
        fprintf('  Saved %d subplot PNG files to %s\n', n_save, out_dir);
    end
end


%% ============================================================
%  Transfer function summary (file + console)
%  ============================================================
function print_tf_summary(krob_per_vertex, gbreak, ho, cfg)
    fid = fopen('tf_summary.txt', 'w');
    Dc_poles = cfg.Dc_poles;
    Dc_poly  = poly(-Dc_poles);

    for src = [1, fid]
        fprintf(src, '====================================================\n');
        fprintf(src, '  Joint LPV Karimi-Krob Synthesis (krob3)\n');
        fprintf(src, '====================================================\n\n');
        fprintf(src, 'Common denominator D_c(s):\n');
        fprintf(src, '  D_c(s) = (s+%.1f)(s+%.1f)(s+%.1f)\n', ...
                Dc_poles(1), Dc_poles(2), Dc_poles(3));
        fprintf(src, '         = s^3 + %.4f s^2 + %.4f s + %.4f\n\n', ...
                Dc_poly(2), Dc_poly(3), Dc_poly(4));

        fprintf(src, 'Joint training certificates:\n');
        fprintf(src, '  gamma    = %.4f\n', gbreak.g);
        fprintf(src, '  gamma_S  = %.4f\n', gbreak.gS);
        fprintf(src, '  gamma_u  = %.4f\n', gbreak.gu);
        fprintf(src, '  gamma_T  = %.4f  (complementary sensitivity)\n', gbreak.gT);
        fprintf(src, '  gamma_RS = %.4f  (robust stability vs Delta_m)\n', gbreak.gRS);
        if gbreak.gRS < 1
            fprintf(src, '  -> Robust stability PASS (gamma_RS < 1)\n\n');
        else
            fprintf(src, '  -> Robust stability FAIL (gamma_RS >= 1)\n\n');
        end

        for vi = 1:cfg.n_vertices
            rho = cfg.rho_vertices(vi);
            theta = krob_per_vertex{vi}.theta;

            fprintf(src, '----------------------------------------------------\n');
            fprintf(src, ' Vertex %d:  rho = %.4f\n', vi, rho);
            fprintf(src, '----------------------------------------------------\n\n');

            % Single-input Krob: only F1
            a0 = theta(1);  a1 = theta(2);  a2 = theta(3);
            fprintf(src, ' F_1(s) [feedback on tau_s]:\n');
            fprintf(src, '   N_1(s) = %+.6e + %+.6e s + %+.6e s^2\n', a0, a1, a2);
            num_poly = [a2, a1, a0];
            try
                z = roots(num_poly);
                fprintf(src, '   Zeros of F_1: ');
                print_complex_list(src, z);
            catch
            end
            fprintf(src, '\n');

            fprintf(src, ' theta vector (3-dim, single-input):\n');
            fprintf(src, '   [%+.6e, %+.6e, %+.6e]\n\n', ...
                    theta(1), theta(2), theta(3));
        end

        if ~isempty(ho) && isfield(ho,'rho')
            fprintf(src, '====================================================\n');
            fprintf(src, ' Held-out validation (interpolated theta(rho))\n');
            fprintf(src, '====================================================\n');
            fprintf(src, ' rho       gamma_S    gamma_u    gamma_T\n');
            for hi = 1:length(ho.rho)
                fprintf(src, ' %-8.4f  %-8.4f   %-8.4f   %-8.4f\n', ...
                        ho.rho(hi), ho.gamma_S(hi), ho.gamma_u(hi), ho.gamma_T(hi));
            end
            fprintf(src, '\n training-gamma (joint) = %.4f\n', gbreak.g);
            fprintf(src, ' Pass criterion suggested: max ho gamma <= 1.5 * training gamma\n');
            max_ho = max([ho.gamma_S; ho.gamma_u; ho.gamma_T]);
            ratio = max_ho / gbreak.g;
            fprintf(src, ' Observed: max_ho_gamma/training_gamma = %.3f -> %s\n\n', ...
                    ratio, ternary(ratio<=1.5,'PASS','REVIEW'));
        end

        fprintf(src, '====================================================\n');
        fprintf(src, ' Runtime usage (LPV barycentric interpolation)\n');
        fprintf(src, '====================================================\n');
        fprintf(src, '   theta(rho) = alpha_lo*theta^(lo) + alpha_hi*theta^(hi)\n');
        fprintf(src, '   alpha_hi = (rho - rho_lo)/(rho_hi - rho_lo)\n');
        fprintf(src, '   alpha_lo = 1 - alpha_hi\n');
        fprintf(src, ' Outside [%.3f, %.3f]: clipped to nearest vertex.\n', ...
                min(cfg.rho_vertices), max(cfg.rho_vertices));
        fprintf(src, '====================================================\n');
    end
    fclose(fid);
    fprintf('  Saved tf_summary.txt\n');
end


%% ============================================================
%  Helpers
%  ============================================================
function print_complex_list(fid, vals)
    if isempty(vals)
        fprintf(fid, '(none)\n');
        return;
    end
    for i = 1:length(vals)
        v = vals(i);
        if abs(imag(v)) < 1e-9
            fprintf(fid, '%.4e ', real(v));
        else
            fprintf(fid, '(%.4e %+.4ei) ', real(v), imag(v));
        end
    end
    fprintf(fid, '\n');
end

function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end


%% ============================================================
%  PK iteration helpers: closed-loop Hurwitz Lyapunov constraint
%  ============================================================

% ---- Build affine A_cl decomposition for each synthesis vertex ----
% A_cl^(j)(theta) = A0^(j) + a0*M0 + a1*M1 + a2*M2
%
% **6-dim REDUCED state space** (rigid body position eliminated):
%   y = [theta_e, dtheta_m, dtheta_l, xK1, xK2, xK3]'
%   where theta_e = theta_m - theta_l (spring deflection)
%
% Why 6-dim instead of 7-dim:
%   The full 7-state system (theta_m, dtheta_m, theta_l, dtheta_l, x_K)
%   has TWO marginally-stable rigid-body modes that Krob CANNOT control or
%   observe (since Krob feedback uses tau_s = Ks*(theta_m - theta_l), the
%   rigid body theta_m + theta_l is invisible). These modes give zero
%   eigenvalues that make strict Lyapunov LMI infeasible.
%   In the 6-dim reduced system, theta_e captures the controllable+observable
%   part, and rigid-body drift is removed. The reduced A_cl is Hurwitz
%   when the closed-loop is stable in the relevant sense.
%
% Equations:
%   y1_dot = dtheta_m - dtheta_l = y2 - y3
%   y2_dot = (p2c*Ks/Jm)*y1 + ((Bm_c-Bm)/Jm)*y2 - (p3c/Jm)*y3
%            - (a0/Jm)*y4 - (a1/Jm)*y5 - (a2/Jm)*y6   (+ inputs)
%   y3_dot = (Ks/Jl)*y1 - (Bl/Jl)*y3                  (+ inputs)
%   y4_dot = y5
%   y5_dot = y6
%   y6_dot = -d0*y4 - d1*y5 - d2*y6 + Ks*y1
%
% Mi affects only row 2:  M_i(2, 3+i) = -1/Jm.
function A_basis = build_Acl_basis(cfg, id, id_comp)
    n_v = cfg.n_vertices;
    Dc_poly = poly(-cfg.Dc_poles);   % [1, d2, d1, d0]
    d2 = Dc_poly(2);  d1 = Dc_poly(3);  d0 = Dc_poly(4);

    A_basis = cell(n_v, 1);

    % Mi matrices are vertex-independent (Jm shared)
    Jm = id.Jm;
    M0 = zeros(6);  M0(2, 4) = -1/Jm;
    M1 = zeros(6);  M1(2, 5) = -1/Jm;
    M2 = zeros(6);  M2(2, 6) = -1/Jm;

    for vi = 1:n_v
        Bm   = id.Bm;       Ks   = id.Ks;
        Jl_v = id.Jl(vi);   Bl_v = id.Bl(vi);

        % Compensation parameters (id_comp; per-vertex Jl)
        Jm_c   = id_comp.Jm;
        Bm_c   = id_comp.Bm;
        Jl_c_v = id_comp.Jl(vi);
        Bl_c_v = id_comp.Bl(vi);     % vector, per-vertex
        p2c = Jm_c / Jl_c_v;
        p3c = Jm_c * Bl_c_v / Jl_c_v;

        A0 = zeros(6);
        % Row 1: theta_e_dot = dtheta_m - dtheta_l
        A0(1, 2) =  1;
        A0(1, 3) = -1;
        % Row 2: dtheta_m_dot
        A0(2, 1) = p2c * Ks / Jm;
        A0(2, 2) = (Bm_c - Bm) / Jm;
        A0(2, 3) = -p3c / Jm;
        % Row 3: dtheta_l_dot
        A0(3, 1) = Ks / Jl_v;
        A0(3, 3) = -Bl_v / Jl_v;
        % Row 4: xK1_dot = xK2
        A0(4, 5) = 1;
        % Row 5: xK2_dot = xK3
        A0(5, 6) = 1;
        % Row 6: xK3_dot
        A0(6, 1) = Ks;
        A0(6, 4) = -d0;
        A0(6, 5) = -d1;
        A0(6, 6) = -d2;

        A_basis{vi} = struct('A0', A0, 'M0', M0, 'M1', M1, 'M2', M2, ...
                             'rho', cfg.rho_vertices(vi));
    end
end

% ---- Build A_cl^(j) given theta_j ----
function A_cl = build_Acl(theta_j, basis_j)
    A_cl = basis_j.A0 + theta_j(1)*basis_j.M0 + ...
           theta_j(2)*basis_j.M1 + theta_j(3)*basis_j.M2;
end

% ---- Eigenvalue-based Hurwitz check across all vertices ----
function [is_stable, max_re, eig_per_vertex] = check_hurwitz(theta_mat, A_basis)
    n_v = length(A_basis);
    eig_per_vertex = cell(n_v, 1);
    max_re = -inf;
    for vi = 1:n_v
        A_cl = build_Acl(theta_mat(:, vi), A_basis{vi});
        e = eig(A_cl);
        eig_per_vertex{vi} = e;
        max_re = max(max_re, max(real(e)));
    end
    is_stable = max_re < 0;
end

% ---- P-step: solve common-P Lyapunov LMI ----
%   Find P > eps_P*I  such that  A_cl^(j)' P + P A_cl^(j) < -eps_lyap * I
%   for all synthesis vertices.
%   Common P = quadratic stability => convex combinations of vertices stable.
%
%   Tries a sequence of progressively smaller eps_lyap values
%   (cfg.pk.eps_retry); accepts the first feasible result. Returns empty
%   P only if ALL retries fail.
function [P, eps_used] = solve_lyap_step(theta_mat, A_basis, cfg)
    n_v = length(A_basis);
    n   = size(A_basis{1}.A0, 1);

    eps_seq = cfg.pk.eps_retry;
    P = []; eps_used = NaN;

    for k = 1:length(eps_seq)
        eps_try = eps_seq(k);
        P_var = sdpvar(n, n, 'symmetric');
        constraints = [P_var >= cfg.pk.eps_P * eye(n)];
        for vi = 1:n_v
            A_cl_v = build_Acl(theta_mat(:, vi), A_basis{vi});
            L_v = A_cl_v.' * P_var + P_var * A_cl_v;
            constraints = [constraints, L_v <= -eps_try * eye(n)]; %#ok<AGROW>
        end
        options = sdpsettings('solver', cfg.solver, 'verbose', 0);
        diagnostics = optimize(constraints, trace(P_var), options);

        if diagnostics.problem == 0 || diagnostics.problem == 4
            P = value(P_var);
            P = (P + P.') / 2;     % symmetrize for numerical safety
            eps_used = eps_try;
            return;
        end
    end
end


%% ============================================================
%  Debug: print numerical values at probe frequencies
%
%  Sanity-checks the synthesized closed loop. For each (vertex, freq),
%  prints |1-alpha_s|, |K_eff|, |Phi|, |G_n^obt|, |G_n^ideal| and the
%  ratio |G_n^obt|/|G_n^ideal|. If ratio == 1, +Krob has matched the
%  ideal model; deviations show where/how it falls short.
%  Also prints |T| = |K_eff|/|Phi| at each probe so the "T near 1
%  everywhere" question can be checked numerically.
%  ============================================================
function debug_print_freq_table(krob_per_vertex, G_m_data, G_l_data, id, cfg)
    probe_freq = [1, 5, 10, 30, 50, 80, 100, 200, 500, 1000];   % rad/s
    s_all   = 1i * cfg.freq_id(:).';
    Dc_all  = polyval(poly(-cfg.Dc_poles), s_all);
    Gn_id_all = id.Ks ./ (id.Jm * s_all.^2);

    [~, idx] = min(abs(cfg.freq_id - probe_freq.'), [], 1);
    idx = unique(idx(:)).';
    probe_w_actual = cfg.freq_id(idx);

    fprintf('  Probe frequencies (rad/s):  %s\n\n', ...
            sprintf('%g  ', probe_w_actual));

    n_v = cfg.n_vertices;
    for vi = 1:n_v
        rho = cfg.rho_vertices(vi);
        theta = krob_per_vertex{vi}.theta;
        G_m = G_m_data{vi};  G_l = G_l_data{vi};
        G_taus = id.Ks * (G_m - G_l);
        p2 = id.Jm/id.Jl(vi);
        p3 = id.Jm*id.Bl(vi)/id.Jl(vi);
        alpha_s = (1+p2)*G_taus + id.Bm.*s_all.*G_m - p3.*s_all.*G_l;

        N1 = theta(1) + theta(2)*s_all + theta(3)*s_all.^2;
        F1 = N1 ./ Dc_all;
        K_eff = F1 .* G_taus;                % single-input Krob
        one_minus_alpha = 1 - alpha_s;
        Phi   = one_minus_alpha + K_eff;
        Gn_obt = G_taus ./ Phi;
        T     = K_eff ./ Phi;

        fprintf('  ----- Vertex %d  rho=%.3f -----\n', vi, rho);
        fprintf('  %-7s %-10s %-10s %-10s %-10s %-10s %-7s %-7s\n', ...
                'omega', '|1-a_s|', '|K_eff|', '|Phi|', '|Gn_obt|', '|Gn_id|', ...
                'ratio', '|T|');
        for j = 1:length(idx)
            k = idx(j);
            w = cfg.freq_id(k);
            v_oms  = abs(one_minus_alpha(k));
            v_ke   = abs(K_eff(k));
            v_phi  = abs(Phi(k));
            v_obt  = abs(Gn_obt(k));
            v_id   = abs(Gn_id_all(k));
            ratio  = v_obt / v_id;
            v_T    = abs(T(k));
            fprintf('  %-7.2f %-10.3e %-10.3e %-10.3e %-10.3e %-10.3e %-7.3f %-7.3f\n', ...
                    w, v_oms, v_ke, v_phi, v_obt, v_id, ratio, v_T);
        end
        fprintf('\n');
    end
end