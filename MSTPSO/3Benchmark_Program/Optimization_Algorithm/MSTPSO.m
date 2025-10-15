function [FB_QPSOS, FW_QPSOS, FA_QPSOS, SE_QPSOS, PB_QPSOS, PW_QPSOS] = MSTPSO(Area, N, D, max_nfes, Pa, AdaptFunc, fun_name)
    %% —— 动态参数系统 —— 
    % (1) Q-learning 参数动态化
    alpha_Qbase = 0.15;      % 基础学习率
    gamma_Qbase = 0.85;      % 基础折扣因子
    eps0    = 0.9;           % 初始探索率
    epsMin  = 0.05;          % 最小探索率
    decayE  = 4e-4;          % 动态衰减系数

    % (2) PSO 速度更新相关参数
    w_params = [0.9, 0.6];   % [初始惯性, 终值惯性]
    c1_params = [2.0, 1.2];  % 认知因子范围
    c2_params = [2.0, 1.0];  % 社会因子范围
    c3_fixed = 1.3;          % 全局因子（固定）  % 目前未显式使用，保留占位

    % (3) FIPS 参数
    k_fips = 4;             % 环形邻居数

    % (4) SWD-PSO 参数
    swd_interval = 20;      % 小世界重连间隔
    p_rewire     = 0.1;     % 重连概率

    % (5) SL-PSO 参数
    m_sl = max(3, ceil(0.1 * N));  % 示例集大小
    sl_interval = 10;              % 示例集更新间隔

    % (6) 停滞/重启参数（按论文）
    gen_stag_limit_pop = 20;        % 群体层面：连续20代
    improve_eps_pop    = 1e-6;      % 群体层面改进阈值
    v_amp_threshold    = 1e-5;      % 速度幅值阈值
    pbest_stag_limit   = 10;        % 个体层面：连续10代
    restart_ratio      = 0.4;       % 重启比例（保留你原值）
    
    % (7) 多样性系统参数
    diversity_K = 15;                  
    div_threshold = [0.25, 0.55];      
    entropy_window = 5;                
    
    %% —— 双层经验池初始化（STM/LTM + PER） —— 
    % 短期池（recent buffer / STM）
    short_C   = 2 * N;
    s_buf_s   = zeros(short_C,1);
    a_buf_s   = zeros(short_C,1);
    r_buf_s   = zeros(short_C,1);
    s2_buf_s  = zeros(short_C,1);
    df_buf_s  = zeros(short_C,1);
    ent_buf_s = zeros(short_C,1);
    lg_buf_s  = zeros(short_C,1);
    p_buf_s   = zeros(short_C,1);
    td_buf_s  = zeros(short_C,1);
    ptr_s     = 1; sz_s = 0;

    % 长期池（elite buffer / LTM）
    long_C    = 5 * N;
    s_buf_l   = zeros(long_C,1);
    a_buf_l   = zeros(long_C,1);
    r_buf_l   = zeros(long_C,1);
    s2_buf_l  = zeros(long_C,1);
    df_buf_l  = zeros(long_C,1);
    ent_buf_l = zeros(long_C,1);
    lg_buf_l  = zeros(long_C,1);
    p_buf_l   = zeros(long_C,1);
    td_buf_l  = zeros(long_C,1);
    ptr_l     = 1; sz_l = 0;

    % 回放/优先级/IS 权重相关超参
    batch_size      = 3 * N;       % B = 3N
    p_L             = 0.6;         % 从LTM抽样比例
    p_S             = 0.4;         % 从STM抽样比例
    alpha_per       = 0.7;         % priority: TD 系数
    gamma_df        = 0.5;         % priority: Δf 系数
    mu_ent          = 0.3;         % priority: 熵 系数
    eps_w           = 1e-6;        % 防零常数
    beta_start      = 0.4;         % IS 起始β
    beta_end        = 1.0;         % IS 终值
    replay_interval_nfes = 500;    % 每500 NFEs 触发一次回放
    % beta 进度（按“可触发次数”预估步进；若估计不准也没关系，后面会min到beta_end）
    num_replays_est = max(1, floor(max_nfes / replay_interval_nfes));
    beta_inc        = (beta_end - beta_start) / num_replays_est;
    replay_count    = 0;
    beta_curr       = beta_start;

    % PSO基本参数/变量
    lb = Area(:,1)';  ub = Area(:,2)';
    vmax = 0.1 * (ub - lb);  vmin = -vmax; %#ok<NASGU> (保留以便后续扩展)
    dim = D;
    nfes = 0;

    % 群体停滞按“代”统计
    gen_no_improve_count = 0;
    last_gen_id = 0;
    bestf_prev_gen = inf;

    % 个体停滞计数
    pbest_stag   = zeros(N,1);         

    prev_bestf = inf; % 仅用于与论文无关的其他逻辑（这里不再用它做停滞）

    % 熵历史缓冲区
    entropy_history = zeros(1, entropy_window);

    % —— DE-邻域搜索参数 —— 
    DE_F = 0.6;  % 和论文一致

    % 状态空间设计
    num_states  = 15;   % 3个熵层级 x 5个base state
    num_actions = 3;    
    Q_tables = zeros(num_states, num_actions, N);

    % —— 初始化 Q-learning 相关变量 —— 
    last_state  = ones(N, 1);
    last_action = randi([1, num_actions], N, 1);

    % 历史适应度记录：fit_hist(i,1)=上代, fit_hist(i,2)=本代
    fit_hist = zeros(N, 2);

    % —— 对立学习初始化 & pbest/gbest 初始化 —— 
    Xrand = zeros(N, dim);
    Xopp  = zeros(N, dim);
    for d = 1:dim
        Xrand(:,d) = lb(d) + (ub(d)-lb(d)) .* rand(N,1);
        Xopp(:,d)  = lb(d) + ub(d) - Xrand(:,d);
    end
    Xall = [Xrand; Xopp];
    fit_all = zeros(2*N, 1);
    for j = 1:2*N
        fit_all(j) = AdaptFunc(Xall(j,:)', fun_name);
        nfes = nfes + 1;
    end
    [~, idx0] = sort(fit_all);
    x    = Xall(idx0(1:N), :);     % 初始位置
    pfit = fit_all(idx0(1:N))';    % 个体最优适应度（行向量）
    pbest= x;                       % 个体最优位置
    [bestf, bestidx] = min(pfit);
    gbest= x(bestidx, :);          % 全局最优位置

    % 初始化适应度历史
    fit_hist(:,1) = pfit;
    fit_hist(:,2) = pfit;

    % —— 初始化拓扑结构 —— 
    v = zeros(N, dim);  % 初始速度全零

    % FIPS 环形邻居
    fips_neighbors = zeros(N, k_fips);
    for i = 1:N
        fips_neighbors(i,:) = mod([i-1-1, i-1-2, i-1+1, i-1+2], N) + 1;
    end

    % SWD 小世界邻接表
    swd_neighbors = cell(N,1);
    for i = 1:N
        swd_neighbors{i} = mod([i-1-1, i-1-2, i-1+1, i-1+2], N) + 1;
    end

    % SL-PSO 示例集
    demo_set = zeros(N, m_sl);
    for i = 1:N
        demo_set(i,:) = randperm(N, m_sl);
    end

    % —— 记录初始收敛数据 —— 
    record_points = round(linspace(0, max_nfes, 51));
    recCount  = 1;
    FB_QPSOS  = zeros(1,51);
    FW_QPSOS  = zeros(1,51);
    FA_QPSOS  = zeros(1,51);
    SE_QPSOS  = zeros(1,51);
    PB_QPSOS  = zeros(51, dim);
    PW_QPSOS  = zeros(51, dim);

    FB_QPSOS(1)               = bestf;
    [FW_QPSOS(1), worst_idx]  = max(pfit);
    FA_QPSOS(1)               = mean(pfit);
    SE_QPSOS(1)               = std(pfit);
    PB_QPSOS(1,:)             = gbest;
    PW_QPSOS(1,:)             = x(worst_idx,:);
    next_record_idx = 2;

    %% —— 主循环 —— 
    while nfes < max_nfes
        iter = floor(nfes / N) + 1;     % 代编号（1-based）
        
        % 动态参数更新
        progress = nfes / max_nfes;
        alphaQ   = alpha_Qbase * exp(-decayE * nfes);
        gammaQ   = gamma_Qbase + 0.1 * progress;
        epsilon  = max(epsMin, eps0 * exp(-decayE * nfes));
        w = w_params(1) - (w_params(1) - w_params(2)) * (progress^1.2);
        c1 = c1_params(1) - (c1_params(1) - c1_params(2)) * progress;
        c2 = c2_params(1) - (c2_params(1) - c2_params(2)) * progress;
        
        % 计算多样性熵（使用改进版，但经验回放仅用其标量值）
        entropy = diversity_entropy_optimized(x, lb, ub, diversity_K);
        entropy_history = [entropy_history(2:end), entropy];
        avg_entropy = mean(entropy_history);
        
        % 熵状态更新
        if avg_entropy < div_threshold(1)
            entropy_state = 1;
        elseif avg_entropy < div_threshold(2)
            entropy_state = 2;
        else
            entropy_state = 3;
        end
        
        % —— SWD小世界重连（按代触发） ——
        if mod(iter, swd_interval) == 0
            for j = 1:N
                nbrs = swd_neighbors{j};
                for kk = 1:length(nbrs)
                    if rand < p_rewire
                        new_nbr = randi(N);
                        while new_nbr == j || ismember(new_nbr, nbrs)
                            new_nbr = randi(N);
                        end
                        nbrs(kk) = new_nbr;
                    end
                end
                swd_neighbors{j} = nbrs;
            end
        end
        
        % —— 每个粒子更新 —— 
        for i = 1:N
            if nfes >= max_nfes, break; end
            
            % 计算基态
            f_old   = fit_hist(i, 2);
            delta_f = fit_hist(i, 1) - fit_hist(i, 2);
            if delta_f < -1e-8
                base_state = 1;
            elseif delta_f < 0
                base_state = 2;
            elseif abs(delta_f) < 1e-8
                base_state = 3;
            else
                base_state = 4;
            end
            
            % 组合状态
            curr_state = min(num_states, max(1, base_state + (entropy_state-1)*5));
            
            % ε-贪婪选择
            if rand < epsilon
                curr_action = randi([1, num_actions]);
            else
                [~, curr_action] = max(Q_tables(curr_state, :, i));
            end
            
            % 速度更新策略
            switch curr_action
                case 1  % FIPS邻居拓扑（按邻居适应度倒数加权）
                    nbrs = fips_neighbors(i,:);
                    fit_nbrs = pfit(nbrs) + 1e-8;
                    raw_w = 1 ./ fit_nbrs;
                    wts = raw_w / sum(raw_w);
                    sum_t = zeros(1, dim);
                    for kk = 1:k_fips
                        sum_t = sum_t + wts(kk) * (pbest(nbrs(kk),:) - x(i,:));
                    end
                    v(i,:) = w * v(i,:) + c2 * sum_t;
                    
                case 2  % 小世界邻居
                    nbrs = swd_neighbors{i};
                    [~, idxm] = min(pfit(nbrs));
                    lbest = x(nbrs(idxm), :);
                    r1 = rand(1,dim);
                    r2 = rand(1,dim);
                    v(i,:) = w * v(i,:) ...
                             + c1*r1 .* (pbest(i,:) - x(i,:)) ...
                             + c2*r2 .* (lbest - x(i,:));
                             
                case 3  % 示例集最优
                    demos = demo_set(i,:);
                    [~, idx_demo] = min(pfit(demos));
                    sbest = x(demos(idx_demo), :);
                    r1 = rand(1,dim);
                    r2 = rand(1,dim);
                    v(i,:) = w * v(i,:) ...
                             + c1*r1 .* (pbest(i,:) - x(i,:)) ...
                             + c2*r2 .* (sbest - x(i,:));
            end

            % 位置更新与边界检查
            x_new = x(i,:) + v(i,:);
            [x_new, v_new] = hybrid_boundary_check(x_new, v(i,:), lb, ub);
            x(i,:) = x_new;
            v(i,:) = v_new;
            
            % 计算新适应度
            f_new = AdaptFunc(x(i,:)', fun_name);
            nfes = nfes + 1;
            
            % —— pbest 更新与个体停滞计数（按论文10代） —— 
            if f_new < pfit(i)
                pfit(i)        = f_new;
                pbest(i, :)    = x(i, :);
                pbest_stag(i)  = 0;      % 重置停滞计数
            else
                pbest_stag(i)  = pbest_stag(i) + 1;
            end

            % —— gbest 更新 —— 
            if f_new < bestf
                bestf = f_new;
                gbest = x(i,:);
            end
            
            % —— 构造奖励（沿用你当前实现的分段式 + 熵微调；若要改回线性权重可替换这里） —— 
            if (f_new - f_old) < -1e-8
                next_base_state = 1; 
                reward = 2 + avg_entropy * 0.5;
            elseif (f_new - f_old) < 0
                next_base_state = 2; 
                reward = 1 + avg_entropy * 0.3;
            elseif abs(f_new - f_old) < 1e-8
                next_base_state = 3; 
                reward = 0.5 * avg_entropy;
            else
                next_base_state = 4; 
                reward = -2;
            end
            next_state = min(num_states, max(1, next_base_state + (entropy_state-1)*5));
            
            % —— 写入 STM（短期池） —— 
            df  = f_old - f_new;          % Δf
            lg  = df;                     
            td  = abs(df) + eps_w;        % 初始 td-error
            s_buf_s(ptr_s)   = curr_state;
            a_buf_s(ptr_s)   = curr_action;
            r_buf_s(ptr_s)   = reward;
            s2_buf_s(ptr_s)  = next_state;
            df_buf_s(ptr_s)  = df;
            ent_buf_s(ptr_s) = avg_entropy;
            lg_buf_s(ptr_s)  = lg;
            p_buf_s(ptr_s)   = i;
            td_buf_s(ptr_s)  = td;
            ptr_s = mod(ptr_s, short_C) + 1;
            sz_s  = min(sz_s+1, short_C);
            
            % —— 在线 Q 表（逐步）更新 —— 
            oldQ  = Q_tables(curr_state, curr_action, i);
            maxQn = max(Q_tables(next_state, :, i));
            Q_tables(curr_state, curr_action, i) = (1-alphaQ)*oldQ + alphaQ*(reward + gammaQ*maxQn);

            % 历史适应度滚动
            last_state(i) = curr_state;
            last_action(i) = curr_action;
            fit_hist(i,1) = fit_hist(i,2);
            fit_hist(i,2) = f_new;

            % —— 每 500 NFEs: 触发一次优先级回放（PER） —— 
            if mod(nfes, replay_interval_nfes) == 0
                % 1) 计算优先级（STM/LTM）
                if sz_s > 0
                    prio_s = alpha_per*td_buf_s(1:sz_s) + gamma_df*abs(df_buf_s(1:sz_s)) + mu_ent*ent_buf_s(1:sz_s) + eps_w;
                else
                    prio_s = [];
                end
                if sz_l > 0
                    prio_l = alpha_per*td_buf_l(1:sz_l) + gamma_df*abs(df_buf_l(1:sz_l)) + mu_ent*ent_buf_l(1:sz_l) + eps_w;
                else
                    prio_l = [];
                end

                % 2) STM Top 10% → LTM 搬运（LTM 满则替换其最低优先级样本）
                if sz_s > 0
                    num_move = max(1, floor(0.10 * sz_s));
                    [~, idx_sorted_s] = sort(prio_s, 'descend');
                    move_idx = idx_sorted_s(1:num_move);
                    for mm = 1:num_move
                        % 拷贝一条到 LTM
                        if sz_l < long_C
                            % 直接写入
                            s_buf_l(ptr_l)   = s_buf_s(move_idx(mm));
                            a_buf_l(ptr_l)   = a_buf_s(move_idx(mm));
                            r_buf_l(ptr_l)   = r_buf_s(move_idx(mm));
                            s2_buf_l(ptr_l)  = s2_buf_s(move_idx(mm));
                            df_buf_l(ptr_l)  = df_buf_s(move_idx(mm));
                            ent_buf_l(ptr_l) = ent_buf_s(move_idx(mm));
                            lg_buf_l(ptr_l)  = lg_buf_s(move_idx(mm));
                            p_buf_l(ptr_l)   = p_buf_s(move_idx(mm));
                            td_buf_l(ptr_l)  = td_buf_s(move_idx(mm));
                            ptr_l = mod(ptr_l, long_C) + 1;
                            sz_l  = sz_l + 1;
                        else
                            % 替换 LTM 中优先级最低的
                            [~, worst_l_idx] = min(prio_l);
                            % 写回
                            s_buf_l(worst_l_idx)   = s_buf_s(move_idx(mm));
                            a_buf_l(worst_l_idx)   = a_buf_s(move_idx(mm));
                            r_buf_l(worst_l_idx)   = r_buf_s(move_idx(mm));
                            s2_buf_l(worst_l_idx)  = s2_buf_s(move_idx(mm));
                            df_buf_l(worst_l_idx)  = df_buf_s(move_idx(mm));
                            ent_buf_l(worst_l_idx) = ent_buf_s(move_idx(mm));
                            lg_buf_l(worst_l_idx)  = lg_buf_s(move_idx(mm));
                            p_buf_l(worst_l_idx)   = p_buf_s(move_idx(mm));
                            td_buf_l(worst_l_idx)  = td_buf_s(move_idx(mm));
                            % 同步优先级缓存
                            prio_l(worst_l_idx) = prio_s(move_idx(mm));
                        end
                    end
                end

                % 3) 采样做 Q 更新：B = 3N
                B  = min(batch_size, sz_s + sz_l);
                if B > 0
                    % 各池样本数（按 0.6:0.4 比例，适配边界）
                    Bl = min(sz_l, max(0, round(B * p_L)));
                    Bs = min(sz_s, B - Bl);
                    if Bl + Bs < B
                        % 如果L/S不足，尽量从另一侧补齐
                        if sz_l - Bl >= (B - (Bl+Bs))
                            Bl = Bl + (B - (Bl+Bs));
                        elseif sz_s - Bs >= (B - (Bl+Bs))
                            Bs = Bs + (B - (Bl+Bs));
                        else
                            B  = Bl + Bs;
                        end
                    end

                    % 计算最新优先级（用于采样权重）
                    if sz_s > 0
                        prio_s = alpha_per*td_buf_s(1:sz_s) + gamma_df*abs(df_buf_s(1:sz_s)) + mu_ent*ent_buf_s(1:sz_s) + eps_w;
                        ps = prio_s / sum(prio_s);
                    else
                        ps = [];
                    end
                    if sz_l > 0
                        prio_l = alpha_per*td_buf_l(1:sz_l) + gamma_df*abs(df_buf_l(1:sz_l)) + mu_ent*ent_buf_l(1:sz_l) + eps_w;
                        pl = prio_l / sum(prio_l);
                    else
                        pl = [];
                    end

                    % 有放回的加权采样（避免工具箱依赖）
                    idxS = [];
                    if Bs > 0 && ~isempty(ps)
                        idxS = weighted_sample_indices(length(ps), Bs, ps);
                    end
                    idxL = [];
                    if Bl > 0 && ~isempty(pl)
                        idxL = weighted_sample_indices(length(pl), Bl, pl);
                    end

                    % 组装 batch
                    % STM
                    if ~isempty(idxS)
                        S_s     = s_buf_s(idxS);
                        A_s     = a_buf_s(idxS);
                        R_s     = r_buf_s(idxS);
                        S2_s    = s2_buf_s(idxS);
                        Pid_s   = p_buf_s(idxS);
                        prob_s  = ps(idxS);      % 采样概率
                        prio_sS = prio_s(idxS);  %#ok<NASGU>
                    else
                        S_s=[]; A_s=[]; R_s=[]; S2_s=[]; Pid_s=[]; prob_s=[];
                    end
                    % LTM
                    if ~isempty(idxL)
                        S_l     = s_buf_l(idxL);
                        A_l     = a_buf_l(idxL);
                        R_l     = r_buf_l(idxL);
                        S2_l    = s2_buf_l(idxL);
                        Pid_l   = p_buf_l(idxL);
                        prob_l  = pl(idxL);
                        prio_lL = prio_l(idxL); %#ok<NASGU>
                    else
                        S_l=[]; A_l=[]; R_l=[]; S2_l=[]; Pid_l=[]; prob_l=[];
                    end

                    % 合并
                    S_b   = [S_s;  S_l];
                    A_b   = [A_s;  A_l];
                    R_b   = [R_s;  R_l];
                    S2_b  = [S2_s; S2_l];
                    PID_b = [Pid_s;Pid_l];
                    Prob_b= [prob_s;prob_l];
                    if isempty(Prob_b), Prob_b = ones(size(S_b)); end
                    Prob_b = Prob_b / sum(Prob_b);

                    % 重要性采样权重（常见做法：w_i = (1 / (N*p_i))^beta, 这里用B替代N）
                    IS_w = (1 ./ max(Prob_b, eps)) / length(Prob_b);
                    IS_w = IS_w .^ beta_curr;
                    % 归一/裁剪，避免数值爆炸
                    IS_w = IS_w / max(IS_w);
                    IS_w = min(IS_w, 10);   % 上限

                    % 批量 Q 更新
                    for bb = 1:length(S_b)
                        ss  = S_b(bb);
                        aa  = A_b(bb);
                        rr  = R_b(bb);
                        ss2 = S2_b(bb);
                        pid = PID_b(bb);
                        oldQ  = Q_tables(ss, aa, pid);
                        maxQn = max(Q_tables(ss2, :, pid));
                        tdErr = (rr + gammaQ*maxQn) - oldQ;
                        Q_tables(ss, aa, pid) = oldQ + alphaQ * IS_w(bb) * tdErr;

                        % 回写 td_error 到对应缓冲区（便于下一轮优先级更准）
                        % 简化：若样本来自STM或LTM，更新其td_error
                        if bb <= length(S_s) && ~isempty(idxS)
                            td_buf_s(idxS(bb)) = abs(tdErr) + eps_w;
                        else
                            jj = bb - length(S_s);
                            if jj >= 1 && jj <= length(S_l) && ~isempty(idxL)
                                td_buf_l(idxL(jj)) = abs(tdErr) + eps_w;
                            end
                        end
                    end

                    % beta 进度
                    replay_count = replay_count + 1;
                    beta_curr = min(beta_end, beta_start + replay_count * beta_inc);
                end
            end
        end % for i = 1:N

        % —— 群体层面停滞检测（按“代”） —— 
        % 若进入了新的一代（以 nfes/N 取整），做一次群体停滞判断
        curr_gen_id = floor(nfes / N);  % 0,1,2,...（0代表初始化那一段）
        if curr_gen_id > last_gen_id
            % 代终结时 bestf 的改进量
            if isfinite(bestf_prev_gen)
                if (bestf_prev_gen - bestf) < improve_eps_pop
                    gen_no_improve_count = gen_no_improve_count + 1;
                else
                    gen_no_improve_count = 0;
                end
            end
            bestf_prev_gen = bestf;
            last_gen_id = curr_gen_id;

            % 速度幅值判据
            maxVelAbs = max(abs(v), [], 'all');

            % 满足任一条件触发群体重启
            if (gen_no_improve_count >= gen_stag_limit_pop) || (maxVelAbs < v_amp_threshold)
                [~, desc_idx] = sort(pfit, 'descend');
                num_re = max(1, floor(restart_ratio * N));
                % 采用自适应尺度（保留你原来的逐步缩放策略）
                sigma = 0.1 * (ub-lb) * exp(-0.5 * (nfes/max_nfes));
                for kk = 1:num_re
                    kidx = desc_idx(kk);
                    x(kidx,:) = gbest + sigma .* randn(1, dim);
                    [x(kidx,:), v(kidx,:)] = hybrid_boundary_check(x(kidx,:), zeros(1,dim), lb, ub);
                    fit_k = AdaptFunc(x(kidx,:)', fun_name);
                    pfit(kidx)  = fit_k;
                    pbest(kidx,:) = x(kidx,:);
                    pbest_stag(kidx) = 0;
                    if fit_k < bestf
                        bestf = fit_k;
                        gbest = x(kidx,:);
                    end
                    nfes = nfes + 1;
                end
                % 重置群体停滞计数
                gen_no_improve_count = 0;
                bestf_prev_gen = bestf;
            end
        end

        % —— 差分进化邻域搜索触发（个体停滞>=10代） —— 
        idx_stag = find(pbest_stag >= pbest_stag_limit);
        if ~isempty(idx_stag)
            % 在 gbest 邻域做 DE 变异
            d_g = sqrt(sum((x - gbest).^2, 2));
            [~, inear] = min(d_g);
            [~, ifar ] = max(d_g);
            Gnear = x(inear, :);
            Gfar  = x(ifar , :);
            Gnew  = Gnear + DE_F*(Gfar - Gnear);
            [Gnew, ~] = hybrid_boundary_check(Gnew, zeros(1,dim), lb, ub);
            Gnew_fit = AdaptFunc(Gnew', fun_name); nfes = nfes + 1;
            if Gnew_fit < bestf
                bestf = Gnew_fit;  gbest = Gnew;
            else
                x(ifar, :) = Gnew;
                pfit(ifar) = Gnew_fit;
            end

            % 对每个停滞粒子的 pbest 邻域做 DE
            for ii = idx_stag'
                d_p = sqrt(sum((x - pbest(ii,:)).^2, 2));
                [~, pnear] = min(d_p);
                [~, pfar ] = max(d_p);
                Pnear = x(pnear, :);
                Pfar  = x(pfar , :);
                Pnew  = Pnear + DE_F*(Pfar - Pnear);
                [Pnew, ~] = hybrid_boundary_check(Pnew, zeros(1,dim), lb, ub);
                Pnew_fit = AdaptFunc(Pnew', fun_name); nfes = nfes + 1;
                if Pnew_fit < pfit(ii)
                    pbest(ii,:) = Pnew;
                    pfit(ii)    = Pnew_fit;
                else
                    x(pfar, :)  = Pnew;
                    pfit(pfar)  = Pnew_fit;
                end
                pbest_stag(ii) = 0;  % 重置停滞计数
            end
        end

        %—— 记录收敛数据 —— 
        while next_record_idx <= 51 && nfes >= record_points(next_record_idx)
            recCount = next_record_idx;
            FB_QPSOS(recCount) = bestf;
            [FW_QPSOS(recCount), worst_idx] = max(pfit);
            FA_QPSOS(recCount) = mean(pfit);
            SE_QPSOS(recCount) = std(pfit);
            PB_QPSOS(recCount,:) = gbest;
            PW_QPSOS(recCount,:) = x(worst_idx,:);
            next_record_idx = next_record_idx + 1;
        end
    end  % while nfes < max_nfes

    %—— 最终输出截断 —— 
    FB_QPSOS = FB_QPSOS(1:51);
    FW_QPSOS = FW_QPSOS(1:51);
    FA_QPSOS = FA_QPSOS(1:51);
    SE_QPSOS = SE_QPSOS(1:51);
    PB_QPSOS = PB_QPSOS(1:51,:);
    PW_QPSOS = PW_QPSOS(1:51,:);
end

%% —— 工具：有放回的加权采样（避免统计工具箱依赖） —— 
function idx = weighted_sample_indices(N, k, prob)
    % 输入:
    %   N    : 母体大小
    %   k    : 采样个数
    %   prob : N x 1 或 1 x N 概率向量（和为1）
    % 输出:
    %   idx  : k x 1，采样索引（有放回）
    prob = prob(:);
    prob = prob / sum(prob);
    cdf  = cumsum(prob);
    r    = rand(k,1);
    idx  = zeros(k,1);
    for t = 1:k
        idx(t) = find(cdf >= r(t), 1, 'first');
        if isempty(idx(t)), idx(t) = N; end
    end
end

%% —— 子函数：剪切边界检查 —— 
function x_i = boundary_check(x_i, lb, ub)
    x_i = min(max(x_i, lb), ub);
end

%% —— 子函数：对立学习初始化 —— 
function x = opposition_initialization(N, dim, lb, ub)
    x = zeros(N, dim);
    for i = 1:dim
        x(:,i) = lb(i) + (ub(i) - lb(i)) .* rand(N, 1);
    end
    x_opp = zeros(N, dim);
    for i = 1:dim
        x_opp(:,i) = lb(i) + ub(i) - x(:,i);
    end
    x_all = [x; x_opp];
    [~, idx] = sort(sum(x_all.^2, 2));
    x = x_all(idx(1:N), :);
end

%% —— 子函数：多样性熵 —— 
function entropy = diversity_entropy(x, lb, ub, K)
    [N, dim] = size(x); %#ok<ASGLU>
    if N < 2
        entropy = 0; return;
    end
    x_norm = (x - lb) ./ (ub - lb);
    dist_matrix = pdist2(x_norm, x_norm);
    avg_dist = mean(dist_matrix, 2);
    if max(avg_dist) < 1e-10
        entropy = 0; return;
    end
    edges = linspace(0, max(avg_dist)*1.01, K+1);
    [counts, ~] = histcounts(avg_dist, edges);
    prob = counts / N;
    prob(prob == 0) = [];
    if isempty(prob)
        entropy = 0;
    else
        entropy = -sum(prob .* log2(prob));
        entropy = min(1, entropy / log2(K));
        if isnan(entropy), entropy = 0; end
    end
end

%% —— 混沌初始化函数 —— 
function x = chaos_initialization(N, dim, lb, ub)
    % Logistic混沌序列生成
    chaos = zeros(N, dim);
    mu = 3.8;  % 混沌参数
    chaos(1,:) = rand(1, dim);
    for i = 2:N
        chaos(i,:) = mu * chaos(i-1,:) .* (1 - chaos(i-1,:));
    end
    % 映射到搜索空间
    x = zeros(N, dim);
    for i = 1:dim
        x(:,i) = lb(i) + (ub(i) - lb(i)) * chaos(:,i);
    end
end

%% —— 混合边界处理 —— 
function [x_new, v_new] = hybrid_boundary_check(x, v, lb, ub)
    x_new = x; v_new = v;
    if rand < 0.7  % 70%反射
        for d = 1:length(x)
            if x(d) < lb(d)
                x_new(d) = 2*lb(d) - x(d);
                v_new(d) = -0.5*v(d);
            elseif x(d) > ub(d)
                x_new(d) = 2*ub(d) - x(d);
                v_new(d) = -0.5*v(d);
            end
            x_new(d) = min(max(x_new(d), lb(d)), ub(d));
        end
    else          % 30%随机重置
        out_mask = (x < lb) | (x > ub);
        if any(out_mask)
            x_new(out_mask) = lb(out_mask) + (ub(out_mask)-lb(out_mask)).*rand(1,sum(out_mask));
            v_new(out_mask) = 0;
        end
    end
end

%% —— 改进的多样性熵计算 —— 
function entropy = diversity_entropy_optimized(x, lb, ub, K)
    [N, dim] = size(x);
    if N < 2
        entropy = 0; return;
    end
    % 标准化
    x_norm = (x - lb) ./ (ub - lb);
    % 1) 距离熵
    dist_matrix = pdist2(x_norm, x_norm);
    avg_dist = mean(dist_matrix, 2);
    if max(avg_dist) < 1e-10
        entropy = 0; return;
    end
    edges = linspace(0, max(avg_dist)*1.01, K+1);
    [counts, ~] = histcounts(avg_dist, edges);
    prob_dist = counts / N; prob_dist(prob_dist == 0) = [];
    H_dist = -sum(prob_dist .* log2(prob_dist + eps));
    H_dist = H_dist / log2(max(length(prob_dist), 2));
    % 2) 维度分布熵
    H_dim = 0;
    for d = 1:dim
        edges_d = linspace(0, 1, min(K,N)+1);
        [counts_d, ~] = histcounts(x_norm(:,d), edges_d);
        prob_d = counts_d / N; prob_d(prob_d == 0) = [];
        if ~isempty(prob_d)
            H_dim = H_dim - sum(prob_d .* log2(prob_d + eps));
        end
    end
    H_dim = H_dim / (dim * log2(max(K,2)));
    % 3) 方差多样性
    var_dims = var(x_norm);
    H_var = mean(var_dims);
    % 4) 局部密度
    knn = min(5, N-1);
    [~, dist_idx] = sort(dist_matrix, 2);
    knn_dists = mean(dist_matrix(sub2ind(size(dist_matrix), repmat((1:N)', 1, knn), dist_idx(:,2:knn+1))), 2);
    H_local = std(knn_dists) / mean(knn_dists);
    % 组合
    w1=0.4; w2=0.3; w3=0.2; w4=0.1;
    entropy = w1*H_dist + w2*H_dim + w3*H_var + w4*H_local;
    entropy = min(1, max(0, entropy));
end
