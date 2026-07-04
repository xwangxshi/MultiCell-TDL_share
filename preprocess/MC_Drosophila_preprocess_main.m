%--------------------------------------------------------------------------
% MultiCell: geometric learning in folding multicellular life
%
% This is the main pre-processing code that SAVES preprocessed files in .mat files
% After this, use the python pre-processing code to save as .pkl
%--------------------------------------------------------------------------
clear all;
close all;

% Specify the directory name for saving the results
outputName = 'myDrosophilaProcessed';
outputPath = fullfile('..','__temporary_data_files',outputName);

% Check if the directory already exists
if isfolder(outputPath)
    error(['Directory "' outputPath '" already exists.']);
else
    mkdir(outputPath);
    disp(['Directory "' outputPath '" created successfully.']);
end

%
% -------------------------------------------------------------------
% Meta data table to store all the paths
% Dataset 1: embryo#1, frame rate 15 sec; embryo#2, frame rate 1 min
% Dataset 2: frame rate 40 sec
% -------------------------------------------------------------------
meta_table = struct();
meta_table(1).data_dir = 'Deconstructing Gastrulation - Data';
meta_table(1).image_data_dirname = 'Img_1620 (intercalations)';
meta_table(1).invagination_filename = 'cell_invagination_time.mat';
meta_table(1).division_filename = 'lineage.mat';
meta_table(1).frame_rate = 15/60; % minutes
meta_table(1).lag = 4; % frame
meta_table(1).VFF_frame = 50; % the frame of VFF onset
meta_table(1).key_event_frame = [50,66,105]; % VFF, CF, PMI
meta_table(1).stable_steps = 24; % 6 minutes
meta_table(1).div_frame_shift = 3;

meta_table(2).data_dir = 'Deconstructing Gastrulation - Data';
meta_table(2).image_data_dirname = '1830';
meta_table(2).invagination_filename = 'Img_201808291830 mit_embryo_information.mat';
meta_table(2).division_filename = 'lineage.mat';
meta_table(2).frame_rate = 60/60; % minutes
meta_table(2).lag = 1; % frame
meta_table(2).VFF_frame = 5; % the frame of VFF onset
meta_table(2).key_event_frame = [5,6,16]; % VFF, CF, PMI
meta_table(2).stable_steps = 6; % 6 minutes
meta_table(2).div_frame_shift = 0;

meta_table(3).data_dir = 'Data 2025';
meta_table(3).image_data_dirname = '7-2-2022 stg two channels (Sequence 2)';
meta_table(3).invagination_filename = '7-2-2022 stg two channels (Sequence 2) mit_embryo_information.mat';
meta_table(3).division_filename = 'lineage.mat';
meta_table(3).frame_rate = 40/60; % minutes
meta_table(3).lag = 2; % frame
meta_table(3).VFF_frame = 30; % the frame of VFF onset
meta_table(3).key_event_frame = [30,44,72]; % VFF, CF, PMI
meta_table(3).stable_steps = 9; % 6 minutes
meta_table(3).div_frame_shift = 0;

meta_table(4).data_dir = 'Data 2025';
meta_table(4).image_data_dirname = '7-2-2022 stg two channels (Sequence 3)';
meta_table(4).invagination_filename = '7-2-2022 stg two channels (Sequence 3) mit_embryo_information.mat';
meta_table(4).division_filename = 'lineage.mat';
meta_table(4).frame_rate = 40/60; % minutes
meta_table(4).lag = 2; % frame
meta_table(4).VFF_frame = 28; % the frame of VFF onset
meta_table(4).key_event_frame = [28,35,68]; % VFF, CF, PMI
meta_table(4).stable_steps = 9; % 6 minutes
meta_table(4).div_frame_shift = 0;

%
% ----------------------
% Run the script
% ----------------------
  for i = [1,2,3,4]
    data_lst = myPreProcess(meta_table(i).data_dir, ...
                    meta_table(i).image_data_dirname, ...
                    meta_table(i).invagination_filename, ...
                    meta_table(i).division_filename, ...
                    outputPath, ...
                    meta_table(i).frame_rate, ...
                    meta_table(i).lag, ...
                    meta_table(i).VFF_frame, ...
                    meta_table(i).key_event_frame, ...
                    meta_table(i).stable_steps, ...
                    meta_table(i).div_frame_shift);

    [num_rea(i), num_rea_stable(i), num_inv(i), num_div(i)] = get_total_num_events(data_lst);
end
fprintf('----------------\n All Completed. \n---------------- \n');




%-----------------
% Main function
%-----------------
function data_lst = myPreProcess(data_dir, image_data_dirname, invagination_filename, division_filename, outputPath, ...
                                frame_rate, lag, VFF_frame, key_event_frame, stable_steps, div_frame_shift)
    
    % ----------------------
    % Step 1: prepare data
    % ----------------------
    
    % loading the mesh and some cell properties:
    [C, E, V] = DG_load_segmented_embryo(fullfile(data_dir, image_data_dirname, 'Mesh')); % raw mesh (segmented and tracked embryo)
    
    % calculating the XYZ coordinates of cell centroids:
    C = DG_calc_cell_centroids(C, V);
    
    % * ---- NOTE: see the video for a sanity check! ----*
    % The div_frame_shift is because the division marked in the data has a slight shift relative to the exact frame where division happens.
    % invagination happens one frame after the marked invagination
    load(fullfile(data_dir,image_data_dirname,invagination_filename));
    load(fullfile(data_dir,image_data_dirname,division_filename));
    cell_invagination_time(cell_invagination_time==0) = nan;
    cell_invagination_time = cell_invagination_time + 1;
    cell_division_time     = lineage.time + div_frame_shift;

    % load domain info
    domain_file = dir(fullfile(data_dir, image_data_dirname,'*_cell_domains.mat'));
    if ~isempty(domain_file)
        load(fullfile(data_dir, image_data_dirname, domain_file(1).name));
    else
        error('No file matching *_cell_domains.mat found in the folder.');
    end

    % collect features into a structure
    data_lst = struct();
    % for t = 1:length(C)-lag
    for t = 1: length(C) - max(lag, stable_steps)

        % get length
        num = length(C{t});

        % get node info
        [cell_pos, cell_area, cell_peri] = GetNodeInfo(C,V,t, 0);
        [mean_curvature, root_gaussian_curvature] = cal_curvature(C,V,t);

        % get domain label
        cell_region_labels = regionLabel(C, t, cell_domain_associations, lineage);
    
        % mark invagination
        invagination_cells = find(ismember(cell_invagination_time,[t-lag:t+lag])); % CAUTION: this will mark invagination in consecutive frames from t-lag to t+lag
        % invagination_cells = find(ismember(cell_invagination_time,[t:t+lag]));
        % invagination_cells = find(cell_invagination_time == t);
    
        % time until invagination (pad 0)
        time_until_invagination = cell_invagination_time - t;
        time_until_invagination(time_until_invagination<0)      = 0;
        time_until_invagination(isnan(time_until_invagination)) = 0;
        if length(time_until_invagination)<num
            time_until_invagination(end+1:num)=0;
        end
        time_until_invagination = time_until_invagination*frame_rate;

        % mark division
        division_id = find(ismember(cell_division_time,[t-lag:t+lag])); % CAUTION: this will mark division in consecutive frames from t-lag to t+lag
        % division_id    = find(cell_division_time == t);
        division_cells = lineage.mother(division_id);
    
        % time until division
        time_until_division = zeros(num,1);
        time_until_division(lineage.mother)=cell_division_time - t;
        time_until_division(time_until_division<0)=0;
        if length(time_until_division)>num
            time_until_division = time_until_division(1:num);
        end
        time_until_division = time_until_division*frame_rate;

        % get cell-pair edges, cell-face triangles, and face-edge incidences
        [cell_pair_lst, cell_face_lst, cell_face_vertex_lst, cell_face_edge_lst] = GetCellAdj(C,V,t,'face');
        cell_pair_next_lst = GetCellAdj(C,t+lag);
        cell_edge_feature_lst = getEdgeInfo(cell_pair_lst,C,V,t);
        [cell_face_feature_lst, cell_face_edge_feature_lst] = getFaceInfo(cell_pair_lst,cell_face_lst,cell_face_vertex_lst,cell_face_edge_lst,C,V,t);

        % mark rearrangement
        lost_pairs = setdiff(cell_pair_lst, cell_pair_next_lst, 'rows');

        % mark pairs that containing invagination or division cells and remove them from the rearrange list
        % rows_to_remove = any(ismember(lost_pairs, [invagination_cells; division_cells]),2);
        invagination_cells_recent = find(ismember(cell_invagination_time,  t-2*lag:t+2*lag));
        division_id_recent        = find(ismember(cell_division_time,      t-2*lag:t+2*lag));
        division_cells_recent     = lineage.mother(division_id_recent);
        rows_to_remove            = any(ismember(lost_pairs, [invagination_cells_recent; division_cells_recent]),2);
        rearrange_pairs           = lost_pairs(~rows_to_remove, :);
        fprintf('Frame %d, total lost pairs: %d, rearrange pairs: %d.\n', t, size(lost_pairs, 1), size(rearrange_pairs, 1));

        % mark stable rearrangement
        stable_lost_pairs      = [];
        stable_rearrange_pairs = [];

        stable_lost_pairs         = get_stable_lost_pairs(C,t,stable_steps);
        invagination_cells_recent = find(ismember(cell_invagination_time,  t-2*lag:t+2*lag));
        division_id_recent        = find(ismember(cell_division_time,      t-2*lag:t+2*lag));
        division_cells_recent     = lineage.mother(division_id_recent);
        rows_to_remove            = any(ismember(stable_lost_pairs, [invagination_cells_recent; division_cells_recent]),2);

        stable_rearrange_pairs    = stable_lost_pairs(~rows_to_remove, :);
 

        fprintf('Frame %d, total stable lost pairs: %d, stable rearrange pairs: %d.\n', t, size(stable_lost_pairs, 1), size(stable_rearrange_pairs, 1));

        % collect
        data_lst(t).cell_domain            = cell_region_labels;
        data_lst(t).cell_pos               = cell_pos;
        data_lst(t).cell_area              = cell_area;
        data_lst(t).cell_peri              = cell_peri;
        data_lst(t).mean_curvature         = mean_curvature;
        data_lst(t).root_gaussian_curvature= root_gaussian_curvature;
        data_lst(t).cell_pair_lst          = cell_pair_lst;
        data_lst(t).cell_edge_feature_lst  = cell_edge_feature_lst;
        data_lst(t).cell_face_lst          = cell_face_lst;
        data_lst(t).cell_face_feature_lst  = cell_face_feature_lst;
        data_lst(t).cell_face_edge_lst     = cell_face_edge_lst;
        data_lst(t).cell_face_edge_feature_lst = cell_face_edge_feature_lst;
        data_lst(t).invagination_cells     = invagination_cells;
        data_lst(t).division_cells         = division_cells;
        data_lst(t).lost_pairs             = lost_pairs;
        data_lst(t).rearrange_pairs        = rearrange_pairs;
        data_lst(t).stable_lost_pairs      = stable_lost_pairs;
        data_lst(t).stable_rearrange_pairs = stable_rearrange_pairs;
        data_lst(t).time_until_invagination= time_until_invagination;
        data_lst(t).time_until_division    = time_until_division;
        
    end            
    
    
    % -------------------
    % Step 2: save data
    % -------------------
    outputPathSub = fullfile(outputPath,image_data_dirname);
    mkdir(outputPathSub)
    
    for t = lag+1:length(data_lst)
        
        cell_domain = data_lst(t).cell_domain;
        node_pos = data_lst(t).cell_pos;
        cell_area = data_lst(t).cell_area;
        cell_peri = data_lst(t).cell_peri;
        
        cell_area_before = data_lst(t-lag).cell_area;
        cell_peri_before = data_lst(t-lag).cell_peri;

        mean_curvature                 = data_lst(t).mean_curvature;
        root_gaussian_curvature        = data_lst(t).root_gaussian_curvature;
        mean_curvature_before          = data_lst(t-lag).mean_curvature;
        root_gaussian_curvature_before = data_lst(t-lag).root_gaussian_curvature;

        
        % pad nan if previous lst is shorter than current
        if length(cell_area_before) < length(cell_area)
           fprintf('In frame %d, length in previous frame shorter than current by %d. \n',t, length(cell_area)-length(cell_area_before));
           cell_area_before(end+1:length(cell_area))=nan;
           cell_peri_before(end+1:length(cell_area))=nan;
           mean_curvature_before(end+1:length(cell_area))=nan;
           root_gaussian_curvature_before(end+1:length(cell_area))=nan;
        end
        
        node_feature = [cell_area cell_peri ...
                        mean_curvature root_gaussian_curvature ...
                        cell_area_before(1:length(cell_area)) cell_peri_before(1:length(cell_area)) ...
                        mean_curvature_before(1:length(cell_area)) root_gaussian_curvature_before(1:length(cell_area))];
        
        % edges and faces
        cell_pair_lst = data_lst(t).cell_pair_lst;
        cell_pair_lst_before = data_lst(t-lag).cell_pair_lst;
        cell_edge_feature_lst = data_lst(t).cell_edge_feature_lst;
        cell_edge_feature_lst_before = data_lst(t-lag).cell_edge_feature_lst;
        cell_face_lst = data_lst(t).cell_face_lst;
        cell_face_feature_lst = data_lst(t).cell_face_feature_lst;
        cell_face_edge_lst = data_lst(t).cell_face_edge_lst;
        cell_face_edge_feature_lst = data_lst(t).cell_face_edge_feature_lst;
        cell_face_lst_before = data_lst(t-lag).cell_face_lst;
        cell_face_feature_lst_before = data_lst(t-lag).cell_face_feature_lst;
        cell_face_edge_lst_before = data_lst(t-lag).cell_face_edge_lst;
        cell_face_edge_feature_lst_before = data_lst(t-lag).cell_face_edge_feature_lst;
        
        % find the same edge in the previous frame, register edge attr
        cell_edge_feature_lst_before_clean = 0*cell_edge_feature_lst;% create the same shape with 0, whenever an edge is not found the value is assigned 0
        [~, old_indices] = ismember(cell_pair_lst, cell_pair_lst_before, 'rows');
        non_zero_old_indices = (old_indices~=0);
        cell_edge_feature_lst_before_clean(non_zero_old_indices,:) = cell_edge_feature_lst_before(old_indices(non_zero_old_indices),:);
        
        edge_attr = [cell_edge_feature_lst cell_edge_feature_lst_before_clean];

        % find the same face in the previous frame, register face attr
        cell_face_feature_lst_before_clean = 0*cell_face_feature_lst;
        if ~isempty(cell_face_lst) && ~isempty(cell_face_lst_before)
            [~, face_old_indices] = ismember(cell_face_lst, cell_face_lst_before, 'rows');
            non_zero_face_old_indices = (face_old_indices~=0);
            cell_face_feature_lst_before_clean(non_zero_face_old_indices,:) = cell_face_feature_lst_before(face_old_indices(non_zero_face_old_indices),:);
        end
        cell_face_feature_lst = [cell_face_feature_lst cell_face_feature_lst_before_clean];

        % find the same face-edge incidence in the previous frame, register incidence attr
        cell_face_edge_feature_lst_before_clean = 0*cell_face_edge_feature_lst;
        cell_face_edge_key = GetCellFaceEdgeKey(cell_face_lst, cell_pair_lst, cell_face_edge_lst);
        cell_face_edge_key_before = GetCellFaceEdgeKey(cell_face_lst_before, cell_pair_lst_before, cell_face_edge_lst_before);
        if ~isempty(cell_face_edge_key) && ~isempty(cell_face_edge_key_before)
            [~, face_edge_old_indices] = ismember(cell_face_edge_key, cell_face_edge_key_before, 'rows');
            non_zero_face_edge_old_indices = (face_edge_old_indices~=0);
            cell_face_edge_feature_lst_before_clean(non_zero_face_edge_old_indices,:) = cell_face_edge_feature_lst_before(face_edge_old_indices(non_zero_face_edge_old_indices),:);
        end
        cell_face_edge_feature_lst = [cell_face_edge_feature_lst cell_face_edge_feature_lst_before_clean];

        % Previous-frame face/incidence topology aligned to current edge ids.
        % This preserves old-style previous endpoint geometry even when the
        % current and previous endpoint faces are not identical.
        [cell_face_lst_previous_topology, cell_face_feature_lst_previous_topology, ...
         cell_face_edge_lst_previous_topology, cell_face_edge_feature_lst_previous_topology] = ...
            BuildPreviousEdgeTopology(old_indices, cell_face_lst_before, cell_face_feature_lst_before, ...
                                      cell_face_edge_lst_before, cell_face_edge_feature_lst_before);

        % mark time until rearrangement
        % HY NOTE: time until rearrangement should properly correspond to the order of cell_pair_list, 
        % therefore it can be saved as it is and *---- does not require cleaning/reordering (similar to edge_length) ----*
        time_until_rearrange = zeros(size(cell_pair_lst,1),1);
        for t1 = length(data_lst):-1:t % interate from the end
            if ~isempty(data_lst(t1).rearrange_pairs) % Inputs A and B must have the same number of columns in the 'rows' case.
                [~, idx] = ismember(cell_pair_lst, data_lst(t1).rearrange_pairs, 'rows');
                time_until_rearrange(idx>0) = t1-t+1; % belong to rearrange_pairs meaning it will rearrange in the NEXT frame, so +1 here
            end
        end
        time_until_rearrange = time_until_rearrange*frame_rate;
        data_lst(t).time_until_rearrange = time_until_rearrange;

        % mark time until stable rearrangement
        stable_time_until_rearrange = zeros(size(cell_pair_lst,1),1);
        for t1 = length(data_lst):-1:t % interate from the end
            if ~isempty(data_lst(t1).stable_rearrange_pairs) % Inputs A and B must have the same number of columns in the 'rows' case.
                [~, idx] = ismember(cell_pair_lst, data_lst(t1).stable_rearrange_pairs, 'rows');
                stable_time_until_rearrange(idx>0) = t1-t+1; % belong to rearrange_pairs meaning it will rearrange in the NEXT frame, so +1 here
            end
        end
        stable_time_until_rearrange = stable_time_until_rearrange*frame_rate;
        data_lst(t).stable_time_until_rearrange = stable_time_until_rearrange;

        fprintf('Frame %d, Remaining number of future rearrangement pairs: %d. \n', t, sum(time_until_rearrange~=0));
    
        
        % organize and clean vectors (removing NaN values and relabel the indices)
        [node_type, node_pos, node_feature, cell_pair_lst, lost_pairs, rearrange_pairs, stable_rearrange_pairs, invagination_cells, division_cells,...
         time_until_invagination, time_until_division, old_indices, new_indices]=...
              GenerateCleanVectors(cell_domain, node_pos, node_feature,...
                                   data_lst(t).cell_pair_lst, data_lst(t).lost_pairs, data_lst(t).rearrange_pairs, data_lst(t).stable_rearrange_pairs, ...
                                   data_lst(t).invagination_cells, data_lst(t).division_cells,...
                                   data_lst(t).time_until_invagination, data_lst(t).time_until_division);
        [cell_face_lst, cell_face_feature_lst, valid_faces, face_old_to_new] = CleanCellFaceVectors(cell_face_lst, cell_face_feature_lst, new_indices);
        [cell_face_edge_lst, cell_face_edge_feature_lst] = CleanCellFaceEdgeVectors(cell_face_edge_lst, cell_face_edge_feature_lst, valid_faces, face_old_to_new);

        % rename cell_pair_lst to edge
        edge = cell_pair_lst;
        
        % save
        fileName = ['DrosophilaWholeEmbryo_frame' num2str(t) '.mat'];
        savePath = fullfile(outputPathSub,fileName);
        save(savePath,  't','frame_rate','lag','VFF_frame','key_event_frame','image_data_dirname', ...
                        'node_type', ...
                        'node_pos', 'node_feature', 'time_until_invagination', 'time_until_division', ...
                        'edge', 'edge_attr', 'time_until_rearrange', 'stable_time_until_rearrange', ...
                        'cell_face_lst', 'cell_face_feature_lst', ...
                        'cell_face_edge_lst', 'cell_face_edge_feature_lst', ...
                        'cell_face_lst_previous_topology', 'cell_face_feature_lst_previous_topology', ...
                        'cell_face_edge_lst_previous_topology', 'cell_face_edge_feature_lst_previous_topology', ...
                        'lost_pairs', 'rearrange_pairs', 'stable_rearrange_pairs',...
                        'invagination_cells', 'division_cells',...
                        'old_indices');
    
        % uncomment to visualize Delaunay
        % showDelaunay(node_pos,edge,T1_pair,edge_attr)
    end
    
    % ---------------------------------------------
    % Step 3: visualize the embryo and save a video
    % ---------------------------------------------
    figure;
    set(gcf, 'WindowState', 'maximized');
    videoFileName = ['CellBehaviors_' image_data_dirname '.mp4'];
    videoFilePath = fullfile('..','__temporary_data_files',videoFileName);
    videoWriter = VideoWriter(videoFilePath, 'MPEG-4');
    videoWriter.FrameRate = 30;
    open(videoWriter);
    for t = lag+1:length(data_lst)
        clf
        % show rearrange pairs
        showVoronoi(C,V,t, ...
            data_lst(t).invagination_cells, data_lst(t).division_cells, data_lst(t).rearrange_pairs, ...
            data_lst(t).time_until_invagination, data_lst(t).time_until_division, data_lst(t).time_until_rearrange, ...
            data_lst(t).cell_pair_lst, ...
            [0 30], [2,1,3]);

        % show stable rearrange pairs
        % showVoronoi(C,V,t, ...
        %     data_lst(t).invagination_cells, data_lst(t).division_cells, data_lst(t).stable_rearrange_pairs, ...
        %     data_lst(t).time_until_invagination, data_lst(t).time_until_division, data_lst(t).stable_time_until_rearrange, ...
        %     data_lst(t).cell_pair_lst, ...
        %     [0 30], [2,1,3]);
        
        frame = getframe(gcf);
        writeVideo(videoWriter, frame);
    end
    close(videoWriter);


    % ------ save another video of tissue domains ------
    figure;
    set(gcf, 'WindowState', 'maximized');
    videoFileName = ['Domains_' image_data_dirname '.mp4'];
    videoFilePath = fullfile('..','__temporary_data_files',videoFileName);
    videoWriter = VideoWriter(videoFilePath, 'MPEG-4');
    videoWriter.FrameRate = 30;
    open(videoWriter);
    for t = lag+1:length(data_lst)
        clf
        
        % plot
        showVoronoiDomain(C,V,t, data_lst(t).cell_domain, [-0.5, 6.5], [2,1,3]);

        frame = getframe(gcf);
        writeVideo(videoWriter, frame);
    end
    close(videoWriter);
    
end



%-----------------
% Util functions
%-----------------
function cell_region_labels = regionLabel(C, t, cell_domain_associations, lineage)
    % convert cell domain association to a feature vector
    classes = cell_domain_associations;
    num_nodes = length(C{t});
    cell_region_labels = zeros(num_nodes, 1);       % initialize the output vector
    
    % add daughter cell indices (legacy)
    % for class_id = 1:9
    %     mother_indices = classes{class_id};  % nodes in this class
    %     is_mother = ismember(lineage.mother, mother_indices);  % logical mask of relevant entries
    %     daughter_indices = lineage.daughters(is_mother, :);     % corresponding daughters
    % 
    %     % Flatten and remove any potential zeros or NaNs (if present)
    %     daughter_indices = unique(daughter_indices(:));
    %     daughter_indices = daughter_indices(~isnan(daughter_indices) & daughter_indices > 0);
    % 
    %     % Add these daughters to the current class
    %     classes{class_id} = unique([classes{class_id}; daughter_indices]);
    % end
    
    % add daughter cell indices: loop through just in case some cells devide twice
    for class_id = 1:9
        current_set = classes{class_id};
        new_cells = current_set;
        % sprintf('Class id: %d, numel: %d',class_id, numel(current_set))
    
        while true
            is_mother = ismember(lineage.mother, new_cells); % a mother cell is a new cell
            daughter_indices = lineage.daughters(is_mother, :);
            daughter_indices = unique(daughter_indices(:));
            daughter_indices = daughter_indices(~isnan(daughter_indices) & daughter_indices > 0);
    
            % Add new daughters if not already in the class
            old_size = numel(current_set);
            current_set = unique([current_set; daughter_indices]);
    
            if numel(current_set) == old_size
                break;  % no new cells added, we're done
            end
    
            new_cells = daughter_indices;  % check next generation
        end
    
        classes{class_id} = current_set;
    end
    
    
    % -------------------------------
    % assign region mask labels
    % 0 -> not assigned
    % 1 -> CF
    % 2 -> VF
    % 3 -> PMG
    % 4 -> Dorsal
    % 5 -> GBE
    % 6 -> Head
    % -------------------------------
    for class_id = 1:9
        node_indices = classes{class_id};
        if ismember(class_id,[4,5,8]) % posterial fold, anterial fold, dorsal
            cell_region_labels(node_indices) = 4;
        elseif ismember(class_id, [6,7]) % GBE1, GBE 2
            cell_region_labels(node_indices) = 5;
        elseif class_id == 9 % head
            cell_region_labels(node_indices) = 6;
        else
            cell_region_labels(node_indices) = class_id;
        end
    end
    
    cell_region_labels = cell_region_labels(1:num_nodes);
     
end


function stable_lost_pairs = get_stable_lost_pairs(C,t,stable_steps)
    % ----------------------
    % find pairs that appears in ALL frames from t - stable_steps+1 to t (start from 1 if t-stable_steps+1 < 1)
    % but do not appear in ANY of the t+1 to t + stable_steps frames
    % ----------------------
    cell_pair_lst_stable_before = [];
    cell_pair_lst_stable_after  = [];

    % stable_before set
    frame_start = max(t-stable_steps+1 , 1);
    for ind = frame_start:t
        cell_pairs = GetCellAdj(C,ind);
        if isempty(cell_pair_lst_stable_before)
            cell_pair_lst_stable_before = cell_pairs;
        else
            cell_pair_lst_stable_before = intersect(cell_pair_lst_stable_before, cell_pairs, 'rows'); % Important! use intersection to find the stable_before
        end
    end
    
    % stable_after set
    for ind = t+1:t+stable_steps
        cell_pairs = GetCellAdj(C,ind);
        cell_pair_lst_stable_after = [cell_pair_lst_stable_after; cell_pairs]; % Important! use union to find the stable_after
    end
    cell_pair_lst_stable_after  = unique(cell_pair_lst_stable_after, 'rows');
    
    stable_lost_pairs = setdiff(cell_pair_lst_stable_before, cell_pair_lst_stable_after, 'rows');
end


function [cleaned_node_type, cleaned_node_pos,cleaned_node_feature,...
          cleaned_cell_pair_lst, cleaned_lost_pairs, cleaned_rearrange_pairs, cleaned_stable_rearrange_pairs, ...
          cleaned_invagination_cells,cleaned_division_cells,...
          cleaned_time_until_invagination, cleaned_time_until_division, ...
          old_indices, new_indices]=...
              GenerateCleanVectors(node_type, node_pos,node_feature,...
                                   cell_pair_lst, lost_pairs, rearrange_pairs, stable_rearrange_pairs, ...
                                   invagination_cells, division_cells,...
                                   time_until_invagination,time_until_division)
    % -----------------------------------------------------------------
    % This function 1. remove nodes with NaN positions
    %               2. Then re-label the indices
    %               3. Then map the features/labels to the new indices
    % Besides the cleaned vectors, also return the old indices
    % which allows mapping the predictions back to the old indices
    % -----------------------------------------------------------------
    % remove nan in node positions
    cleaned_node_pos = node_pos(~any(isnan(node_pos), 2), :);

    % new node indices
    [~, new_indices] = ismember(node_pos, cleaned_node_pos, 'rows');

    % cell pair list
    cleaned_cell_pair_lst      = [new_indices(cell_pair_lst(:,1)) new_indices(cell_pair_lst(:,2))];

    % lost pairs
    if ~isempty(lost_pairs)
        cleaned_lost_pairs    = [new_indices(lost_pairs(:,1)) new_indices(lost_pairs(:,2))];
    else
        cleaned_lost_pairs    = [];
    end

    % rearrange
    if ~isempty(rearrange_pairs)
        cleaned_rearrange_pairs    = [new_indices(rearrange_pairs(:,1)) new_indices(rearrange_pairs(:,2))];
    else
        cleaned_rearrange_pairs    = [];
    end
    
    % stable rearrange
    if ~isempty(stable_rearrange_pairs)
        cleaned_stable_rearrange_pairs = [new_indices(stable_rearrange_pairs(:,1)) new_indices(stable_rearrange_pairs(:,2))];
    else
        cleaned_stable_rearrange_pairs = [];
    end

    valid_invagination_cells   = invagination_cells(invagination_cells<=length(new_indices));
    cleaned_invagination_cells = new_indices(valid_invagination_cells);
    cleaned_invagination_cells = cleaned_invagination_cells(cleaned_invagination_cells>0);
    valid_division_cells       = division_cells(division_cells<=length(new_indices));
    cleaned_division_cells     = new_indices(valid_division_cells);
    cleaned_division_cells     = cleaned_division_cells(cleaned_division_cells>0);
    
    % new features/labels on nodes
    [~, old_indices] = ismember(cleaned_node_pos, node_pos, 'rows');
    cleaned_node_type               = node_type(old_indices);
    cleaned_node_feature            = node_feature(old_indices,:);
    cleaned_time_until_invagination = time_until_invagination(old_indices);
    cleaned_time_until_division     = time_until_division(old_indices);

    assert(size(cleaned_node_feature,1)==size(cleaned_node_pos,1),'error');
end


function [cleaned_cell_face_lst, cleaned_cell_face_feature_lst, valid_faces, face_old_to_new] = CleanCellFaceVectors(cell_face_lst, cell_face_feature_lst, new_indices)
    valid_faces = false(size(cell_face_lst,1),1);
    face_old_to_new = zeros(size(cell_face_lst,1),1);

    if isempty(cell_face_lst)
        cleaned_cell_face_lst = cell_face_lst;
        cleaned_cell_face_feature_lst = cell_face_feature_lst;
        return
    end

    cleaned_cell_face_lst = new_indices(cell_face_lst);
    valid_faces = all(cleaned_cell_face_lst > 0, 2);
    cleaned_cell_face_lst = cleaned_cell_face_lst(valid_faces, :);
    cleaned_cell_face_feature_lst = cell_face_feature_lst(valid_faces, :);
    face_old_to_new(valid_faces) = (1:sum(valid_faces))';
end


function [cleaned_cell_face_edge_lst, cleaned_cell_face_edge_feature_lst] = CleanCellFaceEdgeVectors(cell_face_edge_lst, cell_face_edge_feature_lst, valid_faces, face_old_to_new)
    if isempty(cell_face_edge_lst)
        cleaned_cell_face_edge_lst = cell_face_edge_lst;
        cleaned_cell_face_edge_feature_lst = cell_face_edge_feature_lst;
        return
    end

    face_ids = cell_face_edge_lst(:,1);
    valid_incidence = face_ids > 0 & face_ids <= length(valid_faces) & valid_faces(face_ids);

    cleaned_cell_face_edge_lst = cell_face_edge_lst(valid_incidence, :);
    cleaned_cell_face_edge_lst(:,1) = face_old_to_new(cleaned_cell_face_edge_lst(:,1));
    cleaned_cell_face_edge_feature_lst = cell_face_edge_feature_lst(valid_incidence, :);
end


function cell_face_edge_key = GetCellFaceEdgeKey(cell_face_lst, cell_pair_lst, cell_face_edge_lst)
    if isempty(cell_face_edge_lst)
        cell_face_edge_key = zeros(0,5);
        return
    end

    face_cells = cell_face_lst(cell_face_edge_lst(:,1), :);
    edge_cells = cell_pair_lst(cell_face_edge_lst(:,2), :);
    cell_face_edge_key = [face_cells edge_cells];
end


function [cell_face_lst_previous_topology, cell_face_feature_lst_previous_topology, ...
          cell_face_edge_lst_previous_topology, cell_face_edge_feature_lst_previous_topology] = ...
             BuildPreviousEdgeTopology(old_indices, cell_face_lst_before, cell_face_feature_lst_before, ...
                                       cell_face_edge_lst_before, cell_face_edge_feature_lst_before)
    cell_face_lst_previous_topology = zeros(0,3);
    cell_face_feature_lst_previous_topology = zeros(0,size(cell_face_feature_lst_before,2));
    cell_face_edge_lst_previous_topology = zeros(0,2);
    cell_face_edge_feature_lst_previous_topology = zeros(0,size(cell_face_edge_feature_lst_before,2));

    if isempty(cell_face_edge_lst_before) || isempty(old_indices)
        return
    end

    matched_current_edges = find(old_indices ~= 0);
    if isempty(matched_current_edges)
        return
    end

    previous_edge_to_current = zeros(max(old_indices), 1);
    previous_edge_to_current(old_indices(matched_current_edges)) = matched_current_edges;

    previous_edge_ids = cell_face_edge_lst_before(:,2);
    valid_incidence = previous_edge_ids > 0 & previous_edge_ids <= length(previous_edge_to_current);
    valid_incidence(valid_incidence) = previous_edge_to_current(previous_edge_ids(valid_incidence)) > 0;

    if ~any(valid_incidence)
        return
    end

    selected_face_edge_lst = cell_face_edge_lst_before(valid_incidence, :);
    selected_face_edge_feature_lst = cell_face_edge_feature_lst_before(valid_incidence, :);

    previous_face_old_to_new = zeros(size(cell_face_lst_before,1),1);
    new_face_ids = zeros(size(selected_face_edge_lst,1),1);

    for incidence_id = 1:size(selected_face_edge_lst,1)
        previous_face_id = selected_face_edge_lst(incidence_id,1);
        if previous_face_old_to_new(previous_face_id) == 0
            previous_face_old_to_new(previous_face_id) = size(cell_face_lst_previous_topology,1) + 1;
            cell_face_lst_previous_topology = [cell_face_lst_previous_topology; cell_face_lst_before(previous_face_id,:)];
            cell_face_feature_lst_previous_topology = [cell_face_feature_lst_previous_topology; cell_face_feature_lst_before(previous_face_id,:)];
        end
        new_face_ids(incidence_id) = previous_face_old_to_new(previous_face_id);
    end

    current_edge_ids = previous_edge_to_current(selected_face_edge_lst(:,2));
    cell_face_edge_lst_previous_topology = [new_face_ids current_edge_ids];
    cell_face_edge_feature_lst_previous_topology = selected_face_edge_feature_lst;
end


% (legacy)
% function cell_edge_length_lst = getEdgeInfo(cell_pair_lst,C,V,t)
%     %
%     vertices = {V{t}.coords}';
%     is_used_idx = ~cellfun(@isempty, vertices);
%     vertices(~is_used_idx) = {[nan nan nan]};
%     vertices = cell2mat(vertices);
%     vertices = vertices(:,[1,3,2]);
% 
%     cell_edge_length_lst = zeros(size(cell_pair_lst,1),1);
%     parfor j = 1:size(cell_pair_lst,1)
%         vertex_neigh1 = C{t}(cell_pair_lst(j,1)).vertices;
%         vertex_neigh2 = C{t}(cell_pair_lst(j,2)).vertices;
%         edge = intersect(vertex_neigh1,vertex_neigh2);
% 
%         % assert(length(edge)==2,'error');
%         if  length(edge)==2
%             coor1 = vertices(edge(1),:);
%             coor2 = vertices(edge(2),:);
% 
%             % 20250103 updated
%             edge_vec = coor1-coor2;
%             edge_length = sqrt(sum(edge_vec.^2));
%             % edge_vec = edge_vec/edge_length;
%             % edge_length = exp(-edge_length); % 20250121 comment out, now save raw edge length and leave exp() to the GNN main code
% 
%             % edge_attr = [1 edge_vec(1)*edge_vec(1) edge_vec(1)*edge_vec(2) edge_vec(1)*edge_vec(3) edge_vec(2)*edge_vec(2) edge_vec(2)*edge_vec(3)];
%             % edge_attr = edge_length*edge_attr;
%             % cell_edge_length_lst(j,:) = edge_attr;
%             cell_edge_length_lst(j) = edge_length;
% 
%             % old
%             % cell_edge_length = sqrt((coor1 - coor2).^2);
%             % cell_edge_length = exp(-cell_edge_length);
%             % cell_edge_length_lst(j,:) = cell_edge_length;
%         else
%             fprintf('In frame %d, there is a distored edge. We leave the corresponding edge attr to be 0. \n',t);
%         end
%     end
% end

% (01/25/2025)
function [vol,shear] = calc_vol_shear(vc)

    assert(size(vc,2)==3); % coordinates in 3D

    if size(vc,1) == 3 % 3 points
        % r1, r2, r3 are the 3D coordinates of the 3 triangle vertices
        r1 = vc(1,:);
        r2 = vc(2,:);
        r3 = vc(3,:);
        
        % calculate difference
        r12 = r2-r1;
        r13 = r3-r1;
    
        % let's build a local cooridnate system e1,e2,e3
        % e3 is the normal vector
        e3   = cross(r12,r13);
        e3   = e3/norm(e3);
    
        % we can pick any in-plane direction for e1, let's just pick r12 direction
        e1 = r12/norm(r12);
    
        % e2
        e2 = cross(e1,e3);
        e2 = e2/norm(e2);
    
        % now project the triangle into the e1, e2 plane
        dx = [dot(r12,e1), dot(r13,e1);
              dot(r12,e2), dot(r13,e2)];
    
        dX = [1, 1/2;
              0, sqrt(3)/2];
    
        % calculate deformation
        temp_F=dx/dX;               % deformation gradient
        temp_E=temp_F'*temp_F;      % Cauchy-Green deformation tensor
        I1=trace(temp_E);           % The first invariant
        jacobi=abs(det(temp_F));    % Jacobian
    
        % calculate the local volume and shear order
        vol   = jacobi;
        shear = I1/jacobi-2;
    else
        vol   = 0;
        shear = 0;
    end
end


% (01/25/2025)
function cos_theta = calc_cos(vv)
    assert(size(vv,2)==3);
    if size(vv,1) == 2
       m = vv(1,:);
       n = vv(2,:);
       cos_theta = dot(m,n)/(norm(m)+eps)/(norm(n)+eps); % save division
       cos_theta = max(-1, min(1, cos_theta));           % clip
    else
       cos_theta = 0;
    end
end


% (01/25/2025)
function cell_edge_feature_lst = getEdgeInfo(cell_pair_lst,C,V,t)
    % -------------------------------------------------------------------
    % Output
    % cell_edge_feature_lst N by 1
    % Column 1: junction length
    % -------------------------------------------------------------------

    % get vertex coordinates
    vertices = {V{t}.coords}';
    is_used_idx = ~cellfun(@isempty, vertices);
    vertices(~is_used_idx) = {[nan nan nan]};
    vertices = cell2mat(vertices);

    % initialize edge feature vectors
    cell_edge_feature_lst = zeros(size(cell_pair_lst,1),1);

    for j = 1:size(cell_pair_lst,1)
        % get the edge (the two vertex indices)
        vertex_neigh1 = C{t}(cell_pair_lst(j,1)).vertices;
        vertex_neigh2 = C{t}(cell_pair_lst(j,2)).vertices;
        edge          = intersect(vertex_neigh1,vertex_neigh2);

        % calculate if the edge is normal
        if length(edge)==2
            coor1 = vertices(edge(1),:);
            coor2 = vertices(edge(2),:);

            % calculate edge length
            edge_vec = coor1-coor2;
            edge_length = sqrt(sum(edge_vec.^2));

            % collect
            cell_edge_feature_lst(j,1) = edge_length;
        else
            fprintf('In frame %d, there is a distored edge. We leave the corresponding edge attr to be 0. \n',t);
        end
    end
end


function [cell_face_feature_lst, cell_face_edge_feature_lst] = getFaceInfo(cell_pair_lst,cell_face_lst,cell_face_vertex_lst,cell_face_edge_lst,C,V,t)
    % -------------------------------------------------------------------
    % Output
    % cell_face_feature_lst:       M by 2
    %   Column 1: local vol
    %          2: local shear
    %
    % cell_face_edge_feature_lst:  I by 1
    %   Column 1: opening angle cos for each face-edge incidence in
    %             cell_face_edge_lst
    % -------------------------------------------------------------------

    % get vertex coordinates
    vertices = {V{t}.coords}';
    is_used_idx = ~cellfun(@isempty, vertices);
    vertices(~is_used_idx) = {[nan nan nan]};
    vertices = cell2mat(vertices);

    % get cell coordinates
    centroids = {C{t}.centroid}';
    is_used_idx = ~cellfun(@isempty, centroids);
    centroids(~is_used_idx) = {[nan nan nan]};
    centroids = cell2mat(centroids);

    cell_face_feature_lst = zeros(size(cell_face_lst,1),2);
    cell_face_edge_feature_lst = zeros(size(cell_face_edge_lst,1),1);

    for face_id = 1:size(cell_face_lst,1)
        curr_cells = cell_face_lst(face_id,:);
        vc = centroids(curr_cells,:);
        if any(isnan(vc(:)))
            continue
        end

        [vol, shear] = calc_vol_shear(vc);
        cell_face_feature_lst(face_id,:) = [vol, shear];
    end

    for incidence_id = 1:size(cell_face_edge_lst,1)
        face_id = cell_face_edge_lst(incidence_id,1);
        edge_id = cell_face_edge_lst(incidence_id,2);
        vertex_id = cell_face_vertex_lst(face_id);
        curr_pair = cell_pair_lst(edge_id,:);
        edge_vertices = intersect(C{t}(curr_pair(1)).vertices, C{t}(curr_pair(2)).vertices);
        cell_face_edge_feature_lst(incidence_id,1) = calc_opening_angle_at_vertex(vertex_id, edge_vertices, vertices, V, t);
    end
end


function cos_theta = calc_opening_angle_at_vertex(vertex_id, edge_vertices, vertices, V, t)
    if length(edge_vertices) == 2 && ismember(vertex_id, edge_vertices)
        coor = vertices(vertex_id,:);
        vv = setdiff(V{t}(vertex_id).vertices, edge_vertices);
        vv = vertices(vv,:) - coor;
        cos_theta = calc_cos(vv);
    else
        cos_theta = 0;
    end
end


function [cell_pair_lst, cell_face_lst, cell_face_vertex_lst, cell_face_edge_lst] = GetCellAdj(C,varargin)
    if numel(varargin) == 1
        t = varargin{1};
        V = [];
        mode = 'edge';
    elseif numel(varargin) == 2
        error('Use GetCellAdj(C,t) for edge-only or GetCellAdj(C,V,t,''face'') for face incidences.');
    elseif numel(varargin) == 3
        V = varargin{1};
        t = varargin{2};
        mode = varargin{3};
    else
        error('GetCellAdj expects GetCellAdj(C,t) or GetCellAdj(C,V,t,''face'').');
    end

    n_cells = length(C{t});
    cell_pair_lst = [];
    cell_face_lst = [];
    cell_face_vertex_lst = [];
    cell_face_edge_lst = [];

    for i = 1 : n_cells
        curr_cell_cell = C{t}(i).cells';
        if isempty(curr_cell_cell)
            continue;
        end
        cell_pair = [0*curr_cell_cell+i curr_cell_cell];
        cell_pair_lst = [cell_pair_lst; cell_pair];
    end
    cell_pair_lst = unique(sort(cell_pair_lst, 2), 'rows');

    if ~strcmp(mode,'face')
        return
    end
    if isempty(V)
        error('GetCellAdj needs V when mode is ''face''.');
    end

    for vertex_id = 1:length(V{t})
        curr_cells = V{t}(vertex_id).cells;
        if numel(curr_cells) ~= 3
            continue
        end

        curr_cells = sort(curr_cells(:))';
        if any(curr_cells <= 0) || any(curr_cells > n_cells)
            continue
        end

        % cell_face_vertex_lst(face_id) is the original mesh vertex id that
        % generated this cell-face row.
        cell_face_lst = [cell_face_lst; curr_cells];
        cell_face_vertex_lst = [cell_face_vertex_lst; vertex_id];
    end

    for face_id = 1:size(cell_face_lst,1)
        curr_cells = cell_face_lst(face_id,:);
        face_cell_pairs = [curr_cells([1 2]);
                           curr_cells([1 3]);
                           curr_cells([2 3])];
        [~, edge_indices] = ismember(face_cell_pairs, cell_pair_lst, 'rows');
        valid_edges = edge_indices > 0;
        for pair_id = 1:length(edge_indices)
            if ~valid_edges(pair_id)
                continue
            end
            curr_pair = cell_pair_lst(edge_indices(pair_id),:);
            edge_vertices = intersect(C{t}(curr_pair(1)).vertices, C{t}(curr_pair(2)).vertices);
            valid_edges(pair_id) = length(edge_vertices) == 2;
        end
        cell_face_edge_lst = [cell_face_edge_lst; [face_id + zeros(sum(valid_edges),1), edge_indices(valid_edges)]];
    end
end


function [cell_pos, cell_area, cell_peri] = GetNodeInfo(C,V,t,plotFigure)
    %
    faces = {C{t}.vertices}';
    max_edges = max(cellfun(@length, faces));
    faces = cellfun(@(x) padarray(single(x), [1 - size(x,1), max_edges - size(x,2)], nan, 'post'), faces, 'UniformOutput', false);
    faces = cell2mat(faces);

    cell_pos = {C{t}.centroid}';%HY
    is_used_idx = ~cellfun(@isempty, cell_pos);
    cell_pos(~is_used_idx) = {[nan nan nan]};
    cell_pos = cell2mat(cell_pos);
    cell_pos = cell_pos(:,[1,3,2]); % if you change this sequence, also change the rest of the functions!

    vertices = {V{t}.coords}';
    is_used_idx = ~cellfun(@isempty, vertices);
    vertices(~is_used_idx) = {[nan nan nan]};
    vertices = cell2mat(vertices);
    vertices = vertices(:,[1,3,2]); % if you change this sequence, also change the rest of the functions!

    % calculate area perimeter
    n_cells = length(C{t});
    % cell_area = nan(n_cells, 1, 'single');
    % cell_peri = nan(n_cells, 1, 'single');
    cell_area = nan(n_cells, 1, 'double');
    cell_peri = nan(n_cells, 1, 'double');

    for i = 1 : n_cells
        curr_cell_vertices = C{t}(i).vertices;
        if isempty(curr_cell_vertices)
            continue;
        end
        curr_coords = cell2mat({V{t}(C{t}(i).vertices).coords}');
        [~, score] = pca(curr_coords);
        if size(score,2) < 2
            continue;
        end

        score(end+1,:) = score(1,:); % to complete the polygon loop
        cell_area(i) = polyarea(score(:,1), score(:,2));
        % HY
        poly = polyshape(score(:,1), score(:,2));
        cell_peri(i) = perimeter(poly);
    end
    
    if plotFigure
       figure(1)
       patch('faces', faces, 'vertices', vertices, 'facevertexcdata', cell_peri, 'facecolor', 'flat', 'EdgeColor', [0.5 0.5 0.5], 'EdgeLighting', 'none');
       axis image;
       axis vis3d;
       axis off;
       lighting none;
       set(gca, 'Clipping', 'off');
       axis off;
       colorbar
    end
end


function showDelaunay(cell_pos,cell_pair_lst,T1_pair,cell_edge_length_lst)
    start_cell = cell_pos(cell_pair_lst(:, 1), :);
    end_cell = cell_pos(cell_pair_lst(:, 2), :);
    adj_coordinates = [start_cell, end_cell];

    start_T1 = cell_pos(T1_pair(:, 1), :);
    end_T1 = cell_pos(T1_pair(:, 2), :);
    T1_coordinates = [start_T1, end_T1];

    hold on

    % plot3(adj_coordinates(:, [1, 4])', adj_coordinates(:, [2, 5])', adj_coordinates(:, [3, 6])', 'b');

    cmap = parula;
    color_vector = sum(cell_edge_length_lst,2);
    color_idx = ceil(1 + (size(cmap, 1) - 1) * (color_vector - min(color_vector)) / (max(color_vector) - min(color_vector)));

    for i = 1:size(cell_pair_lst,1)
        x = [adj_coordinates(i, 1), adj_coordinates(i, 4)];
        y = [adj_coordinates(i, 2), adj_coordinates(i, 5)];
        z = [adj_coordinates(i, 3), adj_coordinates(i, 6)];
        color = cmap(color_idx(i), :);
        plot3(x, y, z, 'Color', color,'LineWidth',3);
    end

    plot3(T1_coordinates(:, [1, 4])', T1_coordinates(:, [2, 5])', T1_coordinates(:, [3, 6])', 'r','linewidth',0.5);

    axis image;
    axis vis3d;
    axis off;
    lighting none;
    set(gca, 'Clipping', 'off');
    axis off;
    colorbar
end


function showVoronoi(C,V,t, ...
    invagination_cells, division_cells, rearrange_pairs, ...
    time_until_invagination, time_until_division, time_until_rearrange, ...
    cell_pair_lst, ...
    color_range, axis_seq)
    %
    % --------
    % params
    % invagination_cells: a list of indices
    % division_cells: a list of indices
    % rearrange_pairs: N by 2, each row is a pair of cell indices that rearrange
    %
    % axis_seq: the sequence of axis to plot, e.g. [1,3,2]
    %
    % --------

    % load faces and vertices
    faces = {C{t}.vertices}';
    max_edges = max(cellfun(@length, faces));
    faces = cellfun(@(x) padarray(single(x), [1 - size(x,1), max_edges - size(x,2)], nan, 'post'), faces, 'UniformOutput', false);
    faces = cell2mat(faces);
    
    vertices = {V{t}.coords}';
    is_used_idx = ~cellfun(@isempty, vertices);
    vertices(~is_used_idx) = {[nan nan nan]};
    vertices = cell2mat(vertices);
    vertices = vertices(:,axis_seq);
    
    % -------------------------------
    % plot 1: mark each type of event
    % -------------------------------
    subplot(2,2,1)
    hold on;
    
    % plot the embryo
    patch('faces', faces, 'vertices', vertices, 'facevertexcdata', [.8 .8 .8], 'facecolor', 'flat', ...
        'EdgeColor', [0.9 0.9 0.9], 'EdgeLighting', 'none','LineWidth',1, 'DisplayName','Do nothing');
    
    % mark rearrangment
    rearrange_cells = unique(rearrange_pairs(:));
    patch('faces', faces(rearrange_cells,:), 'vertices', vertices, 'facevertexcdata', [0.8,0,0],'facecolor', 'flat','faceAlpha',0.5, ...
        'EdgeColor', [0.9 0.9 0.9], 'EdgeLighting', 'none','LineWidth',1,'DisplayName','Rearrange');

    % mark invagination
    patch('faces', faces(invagination_cells,:), 'vertices', vertices, 'facevertexcdata', [0,0,0],'facecolor', 'flat','faceAlpha',0.5, ...
        'EdgeColor', [0.9 0.9 0.9], 'EdgeLighting', 'none','LineWidth',1,'DisplayName','Invaginate');

    % mark division
    division_cells = division_cells(division_cells<=size(faces,1)); % because we use t-lag to t+lag, here we need to filter out out-of-bound indices
    patch('faces', faces(division_cells,:), 'vertices', vertices, 'facevertexcdata', [0,0.3,0.8],'facecolor', 'flat','faceAlpha',0.5, ...
        'EdgeColor', [0.9 0.9 0.9], 'EdgeLighting', 'none','LineWidth',1,'DisplayName','Divide');

    lgd = legend;
    lgd.Box = "off";
    lgd.FontSize = 16;
    lgd.NumColumns = 2;

    % some properties
    axis image;
    axis vis3d;
    axis off;
    lighting none;
    set(gca, 'Clipping', 'off');
    % view(84,-52)
    view(90,90)
    zoom(2)

    % -------------------------------
    % plot 2: time until invagination
    % -------------------------------
    time_until_invagination(time_until_invagination==0) = -1;% set to -1 for visualization only
    subplot(2,2,2)
    patch('faces', faces, 'vertices', vertices, 'facevertexcdata', time_until_invagination, ...
        'facecolor', 'flat', 'EdgeColor', [0.9 0.9 0.9], 'EdgeLighting', 'none','LineWidth',1);

    % some properties
    cb2=colorbar('Location', 'north');
    cb2.Title.String = 'Time until invagination (min)';
    cb2.Title.FontSize = 20;
    clim(color_range);
    axis image;
    axis vis3d;
    axis off;
    lighting none;
    set(gca, 'Clipping', 'off');
    % view(84,-52)
    view(90,90)
    zoom(2)

    % -------------------------------
    % plot 3: time until division
    % -------------------------------
    time_until_division(time_until_division==0) = -1;% set to -1 for visualization only
    subplot(2,2,3)
    patch('faces', faces, 'vertices', vertices, 'facevertexcdata', time_until_division, ...
        'facecolor', 'flat', 'EdgeColor', [0.9 0.9 0.9], 'EdgeLighting', 'none','LineWidth',1);

    % some properties
    cb3=colorbar('Location', 'north');
    cb3.Title.String = 'Time until division (min)';
    cb3.Title.FontSize = 20;
    clim(color_range);
    axis image;
    axis vis3d;
    axis off;
    lighting none;
    set(gca, 'Clipping', 'off');
    % view(84,-52)
    view(90,90)
    zoom(2)

    % -------------------------------
    % plot 4: time until rearrange
    % -------------------------------
    time_until_rearrange_cells = map_edge_val_to_cell(cell_pair_lst, time_until_rearrange, @min);
    time_until_rearrange_cells(isnan(time_until_rearrange_cells))=0; % replace nan back to 0 if any, for visualization
    time_until_rearrange_cells(time_until_rearrange_cells==0) = -1; % set to -1 for visualization only
    subplot(2,2,4)
    patch('faces', faces, 'vertices', vertices, 'facevertexcdata', time_until_rearrange_cells, ...
        'facecolor', 'flat', 'EdgeColor', [0.9 0.9 0.9], 'EdgeLighting', 'none','LineWidth',1);

    % some properties
    sgtitle(sprintf('Frame %d',t));
    clim(color_range);
    cb4=colorbar('Location', 'north');
    cb4.Title.String = 'Time until rearrange (min)';
    cb4.Title.FontSize = 20;
    axis image;
    axis vis3d;
    axis off;
    lighting none;
    set(gca, 'Clipping', 'off');
    % view(84,-52)
    view(90,90)
    zoom(2)

    % customized colormap
    myMap = [64 12 12;
             175 23 64;
             % 204 42 82;
             222 124 125;
             255 140 162;
             255 222 201]/255;
    myMap = imresize(myMap,[2048,3],"bilinear");
    myMap(myMap>1)=1; 
    myMap(myMap<0)=0;
    custom_colormap = [.8 .8 .8; myMap]; % gray color for outside range
    colormap(custom_colormap);
end


% a new util function
function cell_val = map_edge_val_to_cell(cell_pair_lst, edge_val, agg_func)
% ----------------------------------------------------------------------
% This function accumulate edge features onto cells
%
% CAUTION: by default, "0" means no event in our project.
%          therefore all zeros are ignored in this function
%          for example, when taking the minimum
%
% Input:
% - cell_pair_lst: N by 2, each row is the two indices of an edge
% - edge_val: N by 1, a feature on the edges
% - agg_func choices: @min, @max
% Output:
% - cell_val: N by 1, features on cells
% ----------------------------------------------------------------------

% initialize
num = max(cell_pair_lst(:));
cell_val = zeros([num 1]);

% replace 0 by nan
edge_val(edge_val==0)=nan;

% duplicate edge_val in two columns
edge_val_expanded = repmat(edge_val,1,2);

% flatten both
cell_pair_flattened = cell_pair_lst(:);
edge_val_flattened = edge_val_expanded(:);

% Get unique indices and their groupings
[unique_indices, ~, group_indices] = unique(cell_pair_flattened);

% accumulate result for each unique index
accum_val = accumarray(group_indices, edge_val_flattened, [], agg_func);

% assign the values to the cells
cell_val(unique_indices)=accum_val;

end


function [num_rea, num_rea_stable, num_inv, num_div] = get_total_num_events(data_lst)
    %
    % count total number of events
    num_rea        = 0;
    num_rea_stable = 0;
    num_inv        = 0;
    num_div        = 0;
    for t = 1:length(data_lst)
        num_rea        = num_rea        + size(data_lst(t).rearrange_pairs,       1);
        num_rea_stable = num_rea_stable + size(data_lst(t).stable_rearrange_pairs,1);
        num_inv        = num_inv        + length(data_lst(t).invagination_cells);
        num_div        = num_div        + length(data_lst(t).division_cells);
    end
    fprintf('Total rearrange %d, stable rearrange %d, invagination %d, division %d. \n', num_rea, num_rea_stable, num_inv, num_div);
end


function [mean_curvature, root_gaussian_curvature] = cal_curvature(C,V,t)
    cells    = {C{t}.cells}';
    vertices = {V{t}.coords}';
    principal_curvatures = zeros(2, length(cells));
    for i = 1:length(cells)
        % find 1st neighbors
        curr_cell_cell = cell2mat(cells(i));
        
        if isempty(curr_cell_cell)
            continue;
        end

    % find 2nd neighbors    
    curr_cell_cell2 = cells(curr_cell_cell);
    curr_cell_cell2 = [curr_cell_cell2{:}];

    % find all vertices within the 2nd neighborhood
    cell_neighborhood = [i, curr_cell_cell, curr_cell_cell2];
    faces_local       = {C{t}(cell_neighborhood).vertices}';
    faces_local       = unique([faces_local{:}]);
    vertices_local    = vertices(faces_local);
    vertices_local    = cell2mat(vertices_local);

    % identify local coordinate system
    centroid = mean(vertices_local, 1);
    vertices_centered = vertices_local - centroid;
    [~, ~, V] = svd(vertices_centered, 'econ');
    vertices_projected = vertices_centered * V;

    %
    x = vertices_projected(:,1);
    y = vertices_projected(:,2);
    z = vertices_projected(:,3);

    A = [x.^2, y.^2, x.*y, x, y, ones(size(x))];
    coefficients = A \ z;

    a = coefficients(1);
    b = coefficients(2);
    c = coefficients(3);

    % Hessian matrix
    H = [2*a, c; c, 2*b];
    principal_curvatures(:,i) = eig(H);

    % scatter3(vertices_local(:,1), vertices_local(:,2), vertices_local(:,3), 30, 'b', 'filled');
    
    end

    mean_curvature          = abs((principal_curvatures(1,:)+principal_curvatures(2,:))/2);
    root_gaussian_curvature = sqrt(abs(principal_curvatures(1,:).*principal_curvatures(2,:)));

    % convert to column vector
    mean_curvature = mean_curvature';
    root_gaussian_curvature = root_gaussian_curvature';
    
end



function showVoronoiDomain(C,V,t, vals, ...
                        color_range, axis_seq)
    %
    % --------
    % params
    % invagination_cells: a list of indices
    % division_cells: a list of indices
    % rearrange_pairs: N by 2, each row is a pair of cell indices that rearrange
    %
    % axis_seq: the sequence of axis to plot, e.g. [1,3,2]
    %
    % --------

    % load faces and vertices
    faces = {C{t}.vertices}';
    max_edges = max(cellfun(@length, faces));
    faces = cellfun(@(x) padarray(single(x), [1 - size(x,1), max_edges - size(x,2)], nan, 'post'), faces, 'UniformOutput', false);
    faces = cell2mat(faces);
    
    vertices = {V{t}.coords}';
    is_used_idx = ~cellfun(@isempty, vertices);
    vertices(~is_used_idx) = {[nan nan nan]};
    vertices = cell2mat(vertices);
    vertices = vertices(:,axis_seq);
    
    
    % plot the embryo
    % patch('faces', faces, 'vertices', vertices, 'facevertexcdata', [.8 .8 .8], 'facecolor', 'flat', ...
    %     'EdgeColor', [0.9 0.9 0.9], 'EdgeLighting', 'none','LineWidth',1, 'DisplayName','Do nothing');

    %
    subplot(2,2,1)
    patch('faces', faces, 'vertices', vertices, 'facevertexcdata', vals, ...
        'facecolor', 'flat', 'EdgeColor', [0.9 0.9 0.9], 'EdgeLighting', 'none','LineWidth',1);

    c1 = colorbar('Location', 'north');
    c1.Ticks = [0 1 2 3 4 5 6];
    c1.TickLabels = {'Not assigned','CF','VF','PMG','Dorsal','GBE','Head'};
    c1.FontSize = 14;
    clim(color_range);
    colormap(lines(7))
    axis image;
    axis vis3d;
    axis off;
    lighting none;
    set(gca, 'Clipping', 'off');
    view(-270,0);
    zoom(2)
    

    subplot(2,2,2)
    patch('faces', faces, 'vertices', vertices, 'facevertexcdata', vals, ...
        'facecolor', 'flat', 'EdgeColor', [0.9 0.9 0.9], 'EdgeLighting', 'none','LineWidth',1);

    c2 = colorbar('Location', 'north');
    c2.Ticks = [0 1 2 3 4 5 6];
    c2.TickLabels = {'Not assigned','CF','VF','PMG','Dorsal','GBE','Head'};
    c2.FontSize = 14;
    clim(color_range);
    colormap(lines(7))
    axis image;
    axis vis3d;
    axis off;
    lighting none;
    set(gca, 'Clipping', 'off');
    view(-90,0);
    zoom(2)


    subplot(2,2,3)
    patch('faces', faces, 'vertices', vertices, 'facevertexcdata', vals, ...
        'facecolor', 'flat', 'EdgeColor', [0.9 0.9 0.9], 'EdgeLighting', 'none','LineWidth',1);

    c3 = colorbar('Location', 'north');
    c3.Ticks = [0 1 2 3 4 5 6];
    c3.TickLabels = {'Not assigned','CF','VF','PMG','Dorsal','GBE','Head'};
    c3.FontSize = 14;
    clim(color_range);
    colormap(lines(7))
    axis image;
    axis vis3d;
    axis off;
    lighting none;
    set(gca, 'Clipping', 'off');
    view(90,-90);
    zoom(2)


    subplot(2,2,4)
    patch('faces', faces, 'vertices', vertices, 'facevertexcdata', vals, ...
        'facecolor', 'flat', 'EdgeColor', [0.9 0.9 0.9], 'EdgeLighting', 'none','LineWidth',1);

    c4 = colorbar('Location', 'north');
    c4.Ticks = [0 1 2 3 4 5 6];
    c4.TickLabels = {'Not assigned','CF','VF','PMG','Dorsal','GBE','Head'};
    c4.FontSize = 14;
    clim(color_range);
    colormap(lines(7))
    axis image;
    axis vis3d;
    axis off;
    lighting none;
    set(gca, 'Clipping', 'off');
    view(-90,90);
    zoom(2)
    
end
