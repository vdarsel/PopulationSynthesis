import pandas as pd
import numpy as np 

import os
from utils.utils_dir import get_folder_sampling, get_data_dir, get_file_path_sampling
from utils.utils_import import import_data, get_info_file
from evaluation.proportion_sampling import compute_proportion_file_from_unique_array_and_df

import duckdb



CAT_ATTRIBUTE_TYPE = ["binary","boolean","category"]
NUM_ATTRIBUTE_TYPE = ["int","float"]

CAT_RARE_VALUE = '__rare__'

def get_frequencies_from_df(df, attr, unique_val):
    res = pd.Series(0.0, index=unique_val)
    ser_temp = df[attr].value_counts(normalize=True)
    res.loc[ser_temp.index] = ser_temp
    return res.to_numpy()



def preprocessing_cat_data_dataframe_sampling(dataset_ref: pd.DataFrame, min_count, cols_cat, other_dataset : list[pd.DataFrame] = []):
    if(len(cols_cat)>0):
        X_new = dataset_ref.copy()
        X_new_list = [df.copy() for df in other_dataset]
        print("Initial categories (training):", dataset_ref[cols_cat].nunique().to_list())
        for column_idx in (cols_cat):
            value_counts = dataset_ref[column_idx].value_counts()
            popular_categories = value_counts[value_counts>=min_count].index
            X_new.loc[~X_new[column_idx].isin(popular_categories),column_idx] = CAT_RARE_VALUE
            for df in X_new_list:
                df.loc[~df[column_idx].isin(popular_categories),column_idx] = CAT_RARE_VALUE
        print("Final categories (training):", X_new[cols_cat].nunique().to_list())
    return X_new, X_new_list


def compute_error(unique_val_dict, dict_proportions, variables):
    errors = []
    for var in variables:
        var_sql = '"' + var.replace('"', '""') + '"'        
        uniques = unique_val_dict[var]
        proportion_target_var = dict_proportions[var]
        err = 0
        for unique, proportion_target in zip(uniques, proportion_target_var):
            unique_sql = str(unique).replace("'", "''")
            proportion_res = duckdb.sql(f"SELECT sum(proportion) as s FROM table_potential_indiv_grouped WHERE {var_sql}='{unique_sql}'").fetchnumpy()['s'][0]

            if proportion_res and proportion_res > 0:
                err += np.power(proportion_res-proportion_target,2)
            # else:
            #     err+= np.power(proportion_target,2) #not computed as it is impossible to correct it if not in the data
        errors.append(np.sqrt(err*len(uniques)))
    # print(errors)
    error = np.mean(errors)
    return error


def perform_IPF(dataset, unique_val_dict, dict_proportions, info, n_sample, max_iter, error_max):
    ##### INITIALISATION RESAMPLING        
    vars = info["Variable_name"].to_numpy()
    vars_sql = ['"' + str(c).replace('"', '""') + '"' for c in vars]
    name_cols = ", ".join(vars_sql)
    # Create a temporary table from the query result
    # ORDER BY: GROUP BY output order is not guaranteed (parallel hash aggregation). A fixed
    # order makes the stochastic rounding below hit the same rows for a given seed.
    duckdb.sql(f"""
        CREATE TEMP TABLE table_potential_indiv_grouped AS
        SELECT {name_cols}, COUNT(*) AS count
        FROM dataset
        GROUP BY {name_cols}
        ORDER BY {name_cols}
    """)

    # Now you can alter the temporary table
    duckdb.sql("ALTER TABLE table_potential_indiv_grouped ADD COLUMN proportion FLOAT;")

    # Update the proportion column
    duckdb.sql("""
        UPDATE table_potential_indiv_grouped
        SET proportion = count * 1.0 / (SELECT SUM(count) FROM table_potential_indiv_grouped)
    """)

    duckdb.sql("""
                ALTER TABLE table_potential_indiv_grouped
                DROP COLUMN count; 
            """)
    error = 1
    epoch = 0
    print("IPF, initial error:", compute_error(unique_val_dict, dict_proportions, vars))
    while((error>error_max)&(epoch<max_iter)):   
        # the error threshold seems to be experience dependant. Depending on the training size, number of variables, the good threshold may evolve
        epoch+=1
        vars_random = np.copy(vars)
        np.random.shuffle(vars_random)
        for var in vars_random:
            var_sql = '"' + var.replace('"', '""') + '"'
            uniques = unique_val_dict[var]
            proportion_target_var = dict_proportions[var]
            for unique, proportion_target in zip(uniques, proportion_target_var):
                unique_sql = str(unique).replace("'", "''")
                proportion_res = duckdb.sql(f"SELECT (proportion) FROM table_potential_indiv_grouped WHERE {var_sql}='{unique_sql}'").fetchnumpy()['proportion']
                sum_res = proportion_res.sum()
                if (sum_res>0):
                    coef = proportion_target/sum_res
                    duckdb.sql(f"UPDATE table_potential_indiv_grouped SET (proportion) = {coef}*proportion WHERE {var_sql}='{unique_sql}'")
        error= compute_error(unique_val_dict, dict_proportions, vars)
        print(error)
    
    duckdb.sql("ALTER TABLE table_potential_indiv_grouped ADD COLUMN count DOUBLE;")
    duckdb.sql(f"""
        UPDATE table_potential_indiv_grouped
        SET count = proportion*{n_sample}
    """)

    # One ordered query: rows and counts stay aligned and come out in the same order every run
    result = duckdb.sql(f"SELECT {name_cols}, count FROM table_potential_indiv_grouped ORDER BY {name_cols}").fetchall()
    rows = [r[:-1] for r in result]
    counts = np.array([r[-1] for r in result], dtype=float)

        
    duckdb.sql("""
               DROP TABLE table_potential_indiv_grouped; 
        """)

    floors = np.floor(counts)
    random_decs = np.random.binomial(1, counts - floors)
    counts_final = (floors + random_decs).astype(int)
    
    if ((counts_final<0).any()):
        print("Warning negative count detected")
        counts_final = np.max([counts_final, np.zeros_like(counts_final)], 0)

    # Create a DataFrame from your rows and the final counts
    df_temp = pd.DataFrame(rows, columns=vars)
    df_temp['temp_counts'] = counts_final

    # Use repeat to expand the rows instantly
    return df_temp.loc[df_temp.index.repeat(df_temp['temp_counts'])].drop(columns='temp_counts')
            



def IPF_refiting_on_generated_population(config, term_model, term):
    
    print("Start IPF refitting")

    if not ("special_model" in config.__dict__.keys()):
        config.special_model= ""
        
    datapath_training = get_data_dir(config)
        
    filename_training = config.filename_training
    
    filename = get_file_path_sampling(config, term_model)
    
    file_train = os.path.join(datapath_training, filename_training)
    
    #################
    ### Load data ###
    #################

    df_info = get_info_file(config)
    
    columns = df_info["Variable_name"].to_numpy()
    name_cat = df_info["Variable_name"][(df_info["Type"].isin(CAT_ATTRIBUTE_TYPE))].to_list()

    def load_data(filename, df_info):
        data = pd.read_csv(filename, sep=";", low_memory=False,usecols=df_info["Variable_name"])
        for idx in df_info[df_info["Type"].isin(CAT_ATTRIBUTE_TYPE)]["Variable_name"]:
            data[idx] = data[idx].astype(str)
        for idx in df_info[df_info["Type"].isin(["int"])]["Variable_name"]:
            data[idx] = data[idx].astype(int)
        for idx in df_info[df_info["Type"].isin(["float"])]["Variable_name"]:
            data[idx] = data[idx].astype(float)
        return data  


    dataset_train = load_data(file_train, df_info)


    min_size_category = config.transform.cat_min_count
    dataset_train, _  = preprocessing_cat_data_dataframe_sampling(dataset_train, min_size_category, name_cat, [])    
    
    df_sample = load_data(filename, df_info)

    dict_unique_values = {}
    for col in columns:
        folder_unique_file =  os.path.join("results","Proportion_save","Unique_Values_Census_2021",filename_training.split(".csv")[0])
        unique_file =  os.path.join(folder_unique_file,f"unique_values_{col}.npy")
        if (not os.path.isfile(unique_file)):
            if (not os.path.isdir(folder_unique_file)):
                os.makedirs(folder_unique_file)
            unique_values = np.sort(dataset_train[col].unique()).astype(str)
        else:   
            unique_values = np.load(unique_file, allow_pickle=True).astype(str)
        dict_unique_values[col] = np.sort(unique_values)
        


    dict_proportions = {}
    for col in columns:
        dict_proportions[col] = get_frequencies_from_df(dataset_train.astype(str), col, dict_unique_values[col])

    refitted_population = perform_IPF(df_sample, dict_unique_values, dict_proportions, df_info, config.n_generation, config.IPF_Refitting.max_iter, config.IPF_Refitting.error_max)
    
    
    sampling_file = get_file_path_sampling(config, term)
    
    refitted_population.to_csv(sampling_file,sep=";", index=False)
    
    print("IPF refitting ended")
    