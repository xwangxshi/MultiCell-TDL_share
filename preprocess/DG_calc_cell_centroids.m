function C = DG_calc_cell_centroids(C, V)

%{
This function calculates the XYZ coordinates of each cell at each time point, and writes it in the relevant field inside the mesh structure C.

Input:
C - a cell array that contains all the info about the cells. The centroid of cell "c" at time point "t" will be written in: "C{t}(c).centroid".
V - a cell array that contains all the info about the vertices.

Output:
C - same as input C, after adding the cell centroids.
%}

fprintf('Calculating cell centroids... ');
count_str = '';
for t = 1 : length(C)
    
    fprintf(repmat('\b', 1, length(count_str)));
    count_str = [num2str(t), '/', num2str(length(C))];
    fprintf(count_str);
    
    tmp_VV = {V{t}.coords}';
    is_used_vertex = ~cellfun(@isempty, tmp_VV);
    VV = nan(length(is_used_vertex), 3);
    VV(is_used_vertex,:) = cell2mat(tmp_VV(is_used_vertex));
    clear tmp_VV;
    
    is_used_cell = ~cellfun(@isempty, {C{t}.vertices}');
    for i = 1 : length(C{t})
        if ~is_used_cell(i)
            continue;
        end
        C{t}(i).centroid = mean(VV(C{t}(i).vertices,:),1);
    end
end
fprintf(newline);
