"""
This file contains a data_prep function
It takes the .pkl dataset file
It returns the data_list_train and data_list_test
"""


import MC_utils as MC_utils

def get_datalist(data_path, args):

    # load data
    video_list = MC_utils.load_dataset(data_path)

    # train/test split
    data_list_train, data_list_test = MC_utils.train_test_split(video_list, args.test_idx_lst, args.train_idx)

    # directional edge -> un-directional edge
    data_list_train = MC_utils.to_undirected(data_list_train)
    data_list_test = MC_utils.to_undirected(data_list_test)

    # Feature normalization
    data_list_train = MC_utils.feature_normalization(data_list_train)
    data_list_test = MC_utils.feature_normalization(data_list_test)

    # replace any nan with 0
    data_list_train = MC_utils.remove_any_nan(data_list_train)
    data_list_test = MC_utils.remove_any_nan(data_list_test)

    # select negative edges
    data_list_train = MC_utils.SepEdge(data_list_train)
    data_list_test = MC_utils.SepEdge(data_list_test)

    # create edge labels for rearrange pairs
    data_list_train = MC_utils.get_edge_labels(data_list_train)
    data_list_test = MC_utils.get_edge_labels(data_list_test)

    # set input information
    data_list_train = MC_utils.set_input(data_list_train, args.task_type, edge_attr_gamma=args.edge_attr_gamma,
                                         input_time_scale=args.input_time_scale)
    data_list_test = MC_utils.set_input(data_list_test, args.task_type, edge_attr_gamma=args.edge_attr_gamma,
                                        input_time_scale=args.input_time_scale)

    # transform the labels
    data_list_train = MC_utils.trans_label(data_list_train, args.trans_label_type, args.label_cutoff_time)
    data_list_test = MC_utils.trans_label(data_list_test, args.trans_label_type, args.label_cutoff_time)

    # set time unit to hour for the alignment task only
    if args.task_type == "alignment":
        data_list_train = MC_utils.time_in_hours(data_list_train)
        data_list_test = MC_utils.time_in_hours(data_list_test)

    # print the length
    print('======================================================')
    print(f'Train data list length is {len(data_list_train)}')
    print(f'Test data list length is {len(data_list_test)}')
    print('======================================================')

    return data_list_train, data_list_test