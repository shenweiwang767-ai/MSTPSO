                                             %% main compare
%setenv('MW_MINGW64_LOC', 'C:\TDM-GCC-64');  （把C语言代码转化matlab语言）
%mex -setup
clear all
close all

%% 路径初始化
  addpath './Optimization_Algorithm'
  Boxf= '../4Benchmark_DataSet/';
  
file_route      = '../4Benchmark_DataSet/';     % 文件存放路径
datestr(now,21)                                 %%输出当前时间和日期             不需要变量记住吗？？？
warning('off');
algorithm_matrix30 = {};                        %储存每组的实验数据
select_Function_Type=[3];                       %选择测试函数种类

for  select_type=select_Function_Type
    algoritm_row30 = 0;                         %储存每组实验数据的索引
    algoritm_row = 0;                           %储存每个测试函数实验数据的索引
    k=0;                                        %算法数记录
    switch select_type
        case 1  %%选择23个测试函数    [1:23]
            addr ='-P100';key_cec=1;select_Benchmark=[1:23];
            
        case 2  %%选择CEC2014测试函数 [1:30]
            addr ='-P200';key_cec=2;select_Benchmark=[1:30];   
            
        case 3  %%选择CEC2017测试函数 [1,3:30]
            addr ='-P300';key_cec=3;select_Benchmark=[1,3:30];
            
        case 4  %%选择CEC2019测试函数 [1:10]
            addr ='-P400';key_cec=4;select_Benchmark=[1:10];
            
        case 5  %%选择CEC2022测试函数 [1:12] 
            addr ='-P500';key_cec=5;select_Benchmark=[1:12]; 
    end
%% 算法参数初始化    
program_index   = [ date,addr ];                        % 文件序号 ( 日期 / P0 P1 P2              date？？？
loop_times    	= 51;                                   % 程序执行 loop_times 次，即进行 loop_times 次实验

population    	= 50;                                  	% 种群规模
Pa           	= .25;                                  % 发现概率
up              = 100;                                  % 搜索上限                                  有用吗？
lp          	= -1;                                   % 搜索下限                                  
flag            = 30;                                   % 单独输出维度为 flag 的求解图
all_rk_mean     = [];                                   %记录平均值的friedman检验数据
all_rk_best     = [];                                   %记录最优值的friedman检验数据
all_C           = [];                                   %记录秩和检验数据
                                                        %记录程序运行时间
record= [];
optimum = [100;200;300;400;500;600;700;800;900;1000;1100;1200;
        1300;1400;1500;1600;1700;1800;1900;2000;2100;2200;2300;2400;2500;2600;2700;2800;2900;3000];
% optimum = [1;1;1;1;1;1;1;1;1;1];   

Select_dim      = 1;                                    % 选择进行多少种维度实验
Totle_Benchmark = select_Benchmark;                     % 选择实验的基准测试函数
Totle_Algorithm = [1,2];        %16,1,5,6,7,8,11,13
Go=[];

% 输出参数初始化
All_FITNESS_BEST(loop_times, 51)    = 0;
All_FITNESS_WORST(loop_times, 51)   = 0;
All_FITNESS_AVERAGE(loop_times, 51) = 0;
All_STANDER_ERROR(loop_times, 51)   = 0;
All_PARAMETER_BEST(loop_times, 2)  = 0;
All_PARAMETER_WORST(loop_times, 2) = 0;
Legend                  = {''};
algorithm_matrix        = {'', '', '', '', '', '', '', '','',''};
fitness_worst_matrix    = [];%有用吗？？？
fitness_average_matrix  = [];%有用吗？？？
stander_orror_matrix    = [];%有用吗？？？

%% 选择基准维度
for dim = 1:Select_dim 
    Benchmark_row=0;            %？？？记录测试函数行数？？？
    switch dim                  %CEC测试函数只有2、10、20、30、50、100维
        case 1
            Dim = 10;       % 2维
        case 2
            Dim = 100;       % 10 维
        case 3
            Dim = 500;       % 30 维
        case 4
            Dim = 1000;      % 50维
        case 5
            Dim = 100;      % 100 维
    end
                             
            
    %% 选择适应度函数
    for Benchmark_index = Totle_Benchmark%是不是可以直接变成select_Benchmark？？？
        Benchmark_row=Benchmark_row+1;
        switch key_cec
            case 1
                [Area, AdaptFunc,Benchmark_Function]=function_23(Dim,lp,Benchmark_index);                                 
            case 2
                AdaptFunc = @cec14_func;
                Benchmark_Function = ['cec14_F',num2str(Benchmark_index)];
                Area = ones(Dim,2);      Area(:,1) = lp;        Area = Area .* 100;  
            case 3    
                AdaptFunc = @cec17_func;
                Benchmark_Function = ['cec17_F',num2str(Benchmark_index)];
                Area = ones(Dim,2);      Area(:,1) = lp;        Area = Area .* 100;
            case 4    
                if Benchmark_index == 1
                    Dim = 9;
                    lp = 8192.0;
                    up = -8192.0;
                elseif Benchmark_index == 2
                    Dim = 16;
                    lp = 16384.0;
                    up = -16384.0;
                elseif Benchmark_index == 3
                    Dim = 18;
                    lp = 4.0;
                    up = -4.0;
                else
                    Dim = 10;
                    lp = 100.0;
                    up = -100.0;
                end
                Area = ones(Dim,2);      Area(:,1) = up;        Area(:,2) = lp;
                if Benchmark_index == 7
                    AdaptFunc = @cec19_func;
                    Benchmark_Function = ['cec19_F',num2str(Benchmark_index)];
                else
                    [AdaptFunc,Benchmark_Function]=CEC2019(lp,Benchmark_index);
                end
                
            case 5    
                AdaptFunc = @cec22_test_func;
                Benchmark_Function = ['cec22_F',num2str(Benchmark_index)];
                Dim=10;
                Area = ones(Dim,2);      Area(:,1) = lp;        Area = Area .* 100;
        end
        
        
        max_nfes 	= 10000*Dim;                                	% 迭代次数max_nfes
        
        
        %%颜色排列：k,b,g,r,c,m,y  (黑、蓝、绿、红、蓝绿、品红、黄)
        %%线型排列：'-','--'':','-.'
        %%线型排列2:'o','+','*','.','x','s(square)','d(diamond)','^','v','>','<','p(pentagram)','h(hexgram)'
        %% 选择优化算法
        AA=1;
        for Algo = Totle_Algorithm
            algoritm_row = algoritm_row + 1;
            k=k+1;
            switch Algo        
                
                case 1
                        Algorithm	= @MSTPSO9;
                        algorithm 	= 'MSTPSO9';  
                        Color       = 'k*-';      % 绘图颜色
                        LW          = 2;        % 绘图线条                           
                        
                case 2
                        Algorithm	= @A2CPSO6;
                        algorithm 	= 'A2CPSO6';
                        Color       = 'm:';      % 绘图颜色
                        LW          = 2;        % 绘图线条                            

                case 3
                        Algorithm	= @RLTPSO;
                        algorithm 	= 'RLTPSO';  
                        Color       = 'g--';      % 绘图颜色
                        LW          = 2;        % 绘图线条   
                        
                case 4
                        Algorithm	= @T_ind20;
                        algorithm 	= 'T_ind20';  
                        Color       = 'r+:';      % 绘图颜色
                        LW          = 2;        % 绘图线条 
                        
                case 5
                        Algorithm	= @T_ind10;
                        algorithm 	= 'T_ind10';  
                        Color       = 'c';      % 绘图颜色
                        LW          = 2;        % 绘图线条 
                        
                case 6
                        Algorithm	= @HSPSO;
                        algorithm 	= 'HSPSO';  
                        Color       = 'm';      % 绘图颜色
                        LW          = 2;        % 绘图线条 

                case 7
                        Algorithm	= @PSO;
                        algorithm 	= 'PSO';  
                        Color       = 'y';      % 绘图颜色
                        LW          = 2;        % 绘图线条                         
                 case 8
                        Algorithm	= @QPSOS;
                        algorithm 	= 'QPSOS';  
                        Color       = 'c--';      % 绘图颜色
                        LW          = 2;        % 绘图线条  
                 case 9
                        Algorithm	= @PSO_DC;
                        algorithm 	= 'PSO_DC';  
                        Color       = 'b';      % 绘图颜色
                        LW          = 2;        % 绘图线条  
                 case 10
                        Algorithm	= @QPSOS;
                        algorithm 	= 'QPSOS';  
                        Color       = 'g';      % 绘图颜色
                        LW          = 2;        % 绘图线条  
                 case 11
                        Algorithm	= @QPSOb; 
                        algorithm 	= 'QPSOb';
                        Color       = 'b:';      % 绘图颜色
                        LW          = 2;        % 绘图线条
                 case 12
                        Algorithm	= @QPSOc;      % 
                        algorithm 	= 'QPSOc';     % 
                        Color       = 'r';      % 绘图颜色
                        LW          = 2;        % 绘图线条 
                case 13
                        Algorithm	= @QPSOd;      %1112
                        algorithm 	= 'QPSOd';  
                        Color       = 'r--';      % 绘图颜色
                        LW          = 2;        % 绘图线条
                case 14
                        Algorithm	= @QPSOe;      %1112
                        algorithm 	= 'QPSOe';  
                        Color       = 'r';      % 绘图颜色
                        LW          = 2;        % 绘图线条
                case 15
                        Algorithm	= @QPSOf;      %1112
                        algorithm 	= 'QPSOf';  
                        Color       = 'c--';      % 绘图颜色
                        LW          = 2;        % 绘图线条
                case 16
                        Algorithm	= @SSO;      %1112
                        algorithm 	= 'SSO';  
                        Color       = 'b:';      % 绘图颜色
                        LW          = 2;        % 绘图线条
                case 17
                        Algorithm	= @GWO;      %1112
                        algorithm 	= 'GWO';  
                        Color       = 'g:';      % 绘图颜色
                        LW          = 2;        % 绘图线条
                case 18
                        Algorithm	= @CCO2;      %1112
                        algorithm 	= 'CCO2';  
                        Color       = 'g:';      % 绘图颜色
                        LW          = 2;        % 绘图线条
                case 19
                        Algorithm	= @SMA;      %1112
                        algorithm 	= 'SMA';  
                        Color       = 'b:';      % 绘图颜色
                        LW          = 2;        % 绘图线条
                case 20
                        Algorithm	= @ISMA;      %1112
                        algorithm 	= 'ISMA';  
                        Color       = 'k';      % 绘图颜色
                        LW          = 2;        % 绘图线条

            end
            g={algorithm};            
            Go=[Go,g];
            %% 开始数值实验主循环                        
            parfor n = 1:loop_times
                tic
                % 对优化算法进行实验
                [FITNESS_BEST, FITNESS_WORST, FITNESS_AVERAGE, STANDER_ERROR, PARAMETER_BEST, PARAMETER_WORST] = Algorithm(Area, population, Dim, max_nfes,Pa,AdaptFunc, Benchmark_index);
%                 All_TIME(n, :)          = toc;
                if key_cec==1
                    All_FITNESS_BEST(n, :)          = FITNESS_BEST;%-optimum(Benchmark_index);
                    All_FITNESS_WORST(n, :)         = FITNESS_WORST;%-optimum(Benchmark_index);
                    All_FITNESS_AVERAGE(n, :)       = FITNESS_AVERAGE;%-optimum(Benchmark_index);
                    All_STANDER_ERROR(n, :)         = STANDER_ERROR;
                else
                    All_FITNESS_BEST(n, :)          = FITNESS_BEST-MAE(key_cec,Benchmark_index,Dim);%-optimum(Benchmark_index);
                    All_FITNESS_WORST(n, :)         = FITNESS_WORST-MAE(key_cec,Benchmark_index,Dim);%-optimum(Benchmark_index);
                    All_FITNESS_AVERAGE(n, :)       = FITNESS_AVERAGE-MAE(key_cec,Benchmark_index,Dim);%-optimum(Benchmark_index);
                    All_STANDER_ERROR(n, :)         = STANDER_ERROR;
                end
                BestX(n,AA)=min(FITNESS_BEST)-MAE(key_cec,Benchmark_index,Dim);
%                 BestX(n,AA)=min(FITNESS_BEST)-optimum(Benchmark_index); 
                %记录每组的实验数据
                algorithm_matrix30(algoritm_row30+n, :) = {n,Benchmark_Function,...
                    algorithm, FITNESS_BEST(51), FITNESS_WORST(51),...
                    FITNESS_AVERAGE(51), STANDER_ERROR(51), Dim, ...
                    max_nfes,loop_times,population};

            end
            
            algoritm_row30 = algoritm_row30 +loop_times;
            
            %% 记录数值实验结果在当前工作区中
%             FITNESS_ELOR    = mean(All_FITNESS_ELOR);
%             FITNESS_ELOI    = mean(All_FITNESS_ELOI);
            
            FITNESS_BEST_1 = min(All_FITNESS_BEST(:,end));
            FITNESS_BEST =mean(All_FITNESS_BEST);
            FITNESS_WORST   = min(All_FITNESS_WORST(:,end));
            FITNESS_AVERAGE = mean(All_FITNESS_BEST(:,end));
            STANDER_ERROR   = mean(All_STANDER_ERROR(:,end));
%             All_TIME_mean        = mean(All_TIME(:,end));
%             STANDER_ERROR   = min(All_FITNESS_BEST(:,end)); 
            data_sole_avg(:,k)     = All_FITNESS_AVERAGE(:,end);
            data_sole_best(:,k)    = All_FITNESS_BEST(:,end);
            [fitmin] = MAE(key_cec,Benchmark_index,Dim);
            data_mae(Benchmark_row,k)   =  abs(FITNESS_BEST (end)-fitmin);
            
            Remainder=max_nfes/50;
             record(end+1) = 1;
        for    recordfes = 1:max_nfes
            if mod(recordfes,Remainder)==0
                record(end+1) = recordfes;     
            end
        end
            
            %% 显示算法的收敛总图
            figure(dim)
            sub_fig = subplot(8,7,Benchmark_index);
            hold on
            if key_cec==1 && Benchmark_index==16
            sub_fig_plot = plot(record, (FITNESS_BEST), Color, 'LineWidth', LW);   %(1:max_nfes)        
            else
            sub_fig_plot = plot(record, (FITNESS_BEST), Color, 'LineWidth', LW);
             set(gca,'yscale','log'); 
            box('on');
            end
            xlabel('Iteration') ;
            ylabel('Fitness') ;
            Legend(algoritm_row, :) = {algorithm};
            legend(Legend(1:algoritm_row), 'Location','best');
            title([Benchmark_Function , '__' , num2str(Dim),'D'])
            
            algorithm_matrix(algoritm_row, :)     = {Benchmark_Function, algorithm, FITNESS_BEST_1, FITNESS_WORST, FITNESS_AVERAGE, STANDER_ERROR, Dim, max_nfes,loop_times,population};
            
%             if Dim == flag
            %% 显示算法每个测试函数的收敛图
                figure( Benchmark_index + 100)
                hold on
                if key_cec==1 && Benchmark_index==16
                   fig_plot = plot( record,(FITNESS_BEST), Color, 'LineWidth', LW);
                else
                    fig_plot = plot( record,(FITNESS_BEST), Color, 'LineWidth', LW);
                set(gca,'yscale','log');
                end
                box('on');
                xlabel('Function Evaluations') ;
                if key_cec==1
                    ylabel('Fitness') ;
                else
                    ylabel('Error value') ;
                end
                legend(Legend(1:algoritm_row), 'Location','best');
                title([Benchmark_Function , '__' ,num2str(Dim),'D'])
%             end
            %储存工作空间的所有数据
            matName = [file_route , Benchmark_Function , '-' , algorithm , '-D' , num2str(Dim) , program_index , '.mat'];
            save(matName)   
            AA=AA+1;
            record=[];
          
        end
        
        %% 显示算法每个测试函数的箱型图
        figure( Benchmark_index + 200)
        hold on
        box('on');
        shuju={BestX};
%         Go=(categorical(Go));
%         Box=boxchart(Go,BestX((1:size(Totle_Algorithm,2)),:));
        Box=boxplotGroup(shuju,'PrimaryLabels',Go);
        xlabel('Algorithm');
        ylabel('Objective function');
        title([Benchmark_Function , '__' ,num2str(Dim),'D'])
        matNameBox = [Boxf , Benchmark_Function , '-' , algorithm , '-D' , num2str(Dim) , program_index , '.mat'];
        save(matNameBox)


        %%  friedman检验数据记录   
        %平均值排名
        [~,~,rk1]=friedman(data_sole_avg);
        close 
        rkmean(Benchmark_row,:)=rk1.meanranks;                           %存储平均值的检验数据
        rk_mean(Benchmark_row,:)=[Benchmark_Function,num2cell(rkmean(Benchmark_row,:)), Dim];  %设置excle的存储格式
        %最优值排名
        [~,~,rk2]=friedman(data_sole_best);
        close 
        rkbest(Benchmark_row,:)=rk2.meanranks;
        rk_best(Benchmark_row,:)=[Benchmark_Function,num2cell(rkbest(Benchmark_row,:)) , Dim];
        Benchmark_name(Benchmark_row,:)  = {Benchmark_Function,'-'};
        rem_pop(Benchmark_row,:)         = {Dim};
        k=0;  %%算法数记录
 
        
        %% 储存每个测试函数的收敛图
            figName     = [file_route 'Figure/' program_index ' Benchmark_' Benchmark_Function '_D_' num2str(Dim) '.fig'];
            svgName     = [file_route 'Figure/' program_index ' Benchmark_' Benchmark_Function '_D_' num2str(Dim) '.svg'];
            pngName     = [file_route 'Figure/' program_index ' Benchmark_' Benchmark_Function '_D_' num2str(Dim) '.png'];
            saveas(fig_plot, figName)
            saveas(fig_plot, svgName) 
            saveas(fig_plot, pngName)  
       %% 储存每个测试函数的BoxPolt
            figNamez     = [Boxf 'Figure/' program_index ' Box of Benchmark_' Benchmark_Function '_D_' num2str(Dim) '.fig'];
            svgNamez     = [Boxf 'Figure/' program_index ' Box of Benchmark_' Benchmark_Function '_D_' num2str(Dim) '.svg'];
            pngNamez     = [Boxf 'Figure/' program_index ' Box of Benchmark_' Benchmark_Function '_D_' num2str(Dim) '.png'];
            E=Box.figure;
            saveas(E, figNamez)
            saveas(E, svgNamez)        
            saveas(E, pngNamez)  
    Go=[];

    end
    %% 所有优化算法在对应基准测试函数上进行数值实验的结果可视化
    figName     = [file_route 'Figure/' program_index ' Benchmark_for_All_D_' num2str(Dim) '.fig'];
    saveas(sub_fig, figName)        %把测试函数收敛总图的数据都保存下来


    %% friedman检验数据和MAE检验数据存储
%————这里必须要两种算法和两个测试函数以上————%
rk_mean(Benchmark_row+1,:) = ['平均排名',num2cell(mean(rkmean)),  Dim];
all_rk_mean                = [all_rk_mean;rk_mean]                    ;
rk_best(Benchmark_row+1,:) = ['平均排名',num2cell(mean(rkbest)),  Dim];
all_rk_best                = [all_rk_best;rk_best]                    ;
out_mae(dim,:)             = ['MAE排名' ,num2cell(mean(data_mae)),Dim];

close all                              %%关闭图像，防止求解不同维度时的混乱

  %%  秩和检验运算

    Alen=size(algorithm_matrix30,1);   %计算测试函数*算法的数量
    Blen=size(Totle_Benchmark,2);      %计算测试函数的数量
    Clen=size(Totle_Algorithm,2);      %计算算法的数量
    WBx_=algorithm_matrix30(:,4);      %保存所有的最优适应度值
    C=ones(Clen-1,Blen);
    for i =1:Alen    
        WBx(i)=sum(WBx_{i,1});          %%把实验数据取出来
    end
    for i = 1:Blen
        A(i,:) = WBx((i-1)*Clen*loop_times+1:(i-1)*Clen*loop_times+loop_times);  %找作为参考的数据，即论文所提算法
        for j=1:(Clen-1)
            
            B(j,:) = WBx((i-1)*Clen*loop_times+loop_times+(j-1)*loop_times+1:(i-1)*Clen*loop_times+loop_times+(j)*loop_times);
            [p,h] = ranksum(A(i,:),B(j,:),0.05);
            C(j,i)=p;
        end
    end
 all_C      =  [all_C;[Benchmark_name,num2cell(C)',rem_pop]];   %记录秩和检验的数据

end    %维度计算

%% 将数据写入到 Excel
% % ------------------ MATLAB 2014b -------------------%
excelName   = [ file_route, 'Benchmark_Excel_P_', num2str(program_index),'.xls'];
rowName     = {'基准测试函数', '优化算法', '最优解', '最差解', '平均值', '标准差', '求解维度', '迭代次数','实验组数','种群规模','时间'};
zhiname     = ['优化算法',cellstr(Legend(1:size(Totle_Algorithm,2))'),'求解维度'];

% %————————导出每组实验数据————————% %
rowName30     = {'实验次数','基准测试函数', '优化算法', '最优解', '最差解', '平均值', '标准差', '求解维度', '迭代次数','实验组数','种群规模'};
xlswrite(excelName, rowName30,  ['实验数据汇总'], 'A1');
xlswrite(excelName, algorithm_matrix30, ['实验数据汇总'], 'A2');

% %————————导出平均后的实验数据————————% %
xlswrite(excelName, rowName,  algorithm, 'A1');
xlswrite(excelName, algorithm_matrix, algorithm, 'A2');

% %————————导出friedman检验数据————————% %
xlswrite(excelName, zhiname, ['friedman排名_平均值'], 'A1');
xlswrite(excelName, all_rk_mean, ['friedman排名_平均值'], 'A2');
xlswrite(excelName, zhiname, ['friedman排名_最优值'], 'A1');
xlswrite(excelName, all_rk_best, ['friedman排名_最优值'], 'A2');

% %————————导出MAE检验数据————————% %
xlswrite(excelName, zhiname, ['MAE排名'], 'A1');
xlswrite(excelName, out_mae, ['MAE排名'], 'A2');

% %————————导出秩和检验数据————————% %
xlswrite(excelName,zhiname, ['秩和检验'], 'A1');
xlswrite(excelName, all_C,  ['秩和检验'], 'A2');

end
datestr(now,21)     %输出结束时间和日期


