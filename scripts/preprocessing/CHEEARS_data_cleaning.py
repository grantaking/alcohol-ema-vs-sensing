# DEFUNCT — this script is no longer part of the preprocessing pipeline.
# run_preprocessing.sh uses pre-cleaned am_bing.csv / pm_bing.csv in data/ema/source/.
# %%
import pandas as pd
import os
import numpy as np

data_dir = 'data/ema/raw/Raw CHEEARS Data - End of 2023/'
output_dir = 'data/ema/processed'

# %%
##############################
## Data Cleaning
##############################
## Creating column renaming matrix to map non-standard columns to standard columns
col_matrix = {
               'drink_consequences_1st':'first_drink_consequences',
               'drink_time_started':'single_drink_time_started',
               'drink_time_ended':'single_drink_time_ended',
               'drink_count':'single_drink_count', 
               'drink_type':'single_drink_type',
               'drink_location':'single_drink_location',
               'drink_other_location':'single_drink_other_location',
               'drink_companion_count':'single_drink_companion_count',
               'drink_other_companions':'single_drink_companion_other',
               'drink_dom':'single_drink_dom',
               'drink_warm':'single_drink_warm',
               'drink_consequences':'single_drink_consequences',
               'nondrink_other_companions':'nondrink_companion_other',
               'single_drink_other_companions':'single_drink_companion_other'
               }
# %%
## Appending all daily survey files

df = pd.DataFrame()
for filename in os.listdir(data_dir):
    f = os.path.join(data_dir, filename)
    PID = 'p' + filename[4:-4]
    if (os.path.isfile(f)) & (filename[-4:]=='.csv'):
        try:
            tempdf = pd.read_csv(f)
        except:
            raise ValueError('Unable to convert file to pandas df: ' + filename)
            continue
        tempdf['PID'] = PID
        tempdf.rename(columns=col_matrix, errors='ignore', inplace=True)
        try:
            df = pd.concat([df,tempdf], axis=0)
        except:
            raise ValueError('Unable to concat file to main df: ' + filename)
# %%
## Dropping non-standard columns that we are not mapping
df.drop(['first_drink_companion_names\t',
        'second_drink_companion_names\t',
        'nondrink_companion_names\t',
        'single_drink_companion_names-1',
        'nondrink_companion_names-1',
        'second_drink_companion_name',
        'nondrink_drink_companion_names',
        'Second_drink_companion_names',
        'Location Latitude',
        'Location Longitude',
        'BAC Backup',
        'drink_time_started_1st',
        'drink_time_ended_1st',
        'drink_count_1st',
        'drink_type_1st',
        'drink_location_1st',
        'drink_other_location_1st',
        'drink_companion_count_1st',
        'drink_companion_initials_1st',
        'drink_other_companions_1st',
        'drink_dom_1st',
        'drink_warm_1st',
        'drink_time_started_2nd',
        'drink_time_ended_2nd',
        'drink_count_2nd',
        'drink_type_2nd',
        'drink_other_location_2nd',
        'drink_companion_count_2nd',
        'drink_companion_initials_2nd',
        'drink_other_companions_2nd',
        'drink_dom_2nd',
        'drink_warm_2nd',
        'drink_consequences_2nd',
        'drink_companion_initials',
        'nondrink_companion_names_OLD',
        'single_drink_companion_initials',
        'first_drink_companion_initials',
        'first_drink_other_companions',
        'second_drink_companion_initials',
        'second_drink_other_companions',
        'nondrink_companion_initials'], axis=1, inplace=True)
# %%
## Dropping other columns that are messy (companion names) or useless (BAC)
df.drop(['bac',
         'BAC_backup',
         'single_drink_companion_names',
         'first_drink_companion_names',
         'second_drink_companion_names',
         'nondrink_companion_names',
         'BACtrack'], axis=1, inplace=True)
## Dropping all Breathalyzer surveys (useless according to Aidan)
df = df.loc[df['Survey'].isin(['Breathalyzer','Breathalyzer-2'])==False].copy()


# %%
## Subsetting to only taken surveys since all other data is missing
df = df.loc[df['Notification Status']=='taken']
df.drop(['Notification Status'], axis=1, inplace=True)
# %%
## Aggregating Survey version Variables
## Individual survey versions don't seem to be relevant to data analysis
condlist = [df['Survey'].isin(['AM Survey','AM Survey-2','AM Survey-3','AM Survey-4']),
            df['Survey'].isin(['PM Survey ','PM Survey-2','PM Survey-2 ','PM Survey-3'])]
choicelist = ['AM Survey','PM Survey']
df['Survey_agg'] = np.select(condlist,choicelist,None)
df.drop('Survey', axis=1, inplace=True)

# %%
## Fixing format of Date Variable
df['Date/Time'] = pd.to_datetime(df['Date/Time'],errors='coerce',utc=True)
df['Date'] = df['Date/Time'].dt.date

# %%
## second_drink_consequences variable has empty strings instead of missing
df['second_drink_consequences'] = np.where(df['second_drink_consequences']=='',
                                            np.nan,
                                            df['second_drink_consequences'])

# %%
#################################################
## For sets of dummies that were interpreted as numeric, turn them back to text
## and pad them with the correct number of leading zeros to get correct length.
## Length is based on total number of multiple choice options in the codebook.
#################################################

## Note - this assumes that all survey versions are the same for these variables
## I.e. that the intended padlength is consistent + correct, which we have to trust
## is the case. It seems to not be the case for the companion names variables,
## so I have excluded those from this process

dumlength_list = [
    ('single_drink_type', 4),
    ('single_drink_location', 9),
    ('single_drink_companion_other', 5),
    ('single_drink_alone_reason', 5),
    ('single_drink_alone_activity', 9),
    ('first_drink_type', 4),
    ('first_drink_location', 9),
    ('first_drink_companion_other', 5),
    ('first_drink_alone_reason', 5),
    ('first_drink_alone_activity', 9),
    ('second_drink_type', 4),
    ('second_drink_location', 9),
    ('second_drink_companion_other', 5),
    ('second_drink_alone_reason', 5),
    ('second_drink_alone_activity', 9) ,
    ('nondrink_activities', 11),
    ('nondrink_location', 9),
    ('nondrink_companion_other', 5),
    ('nondrink_alone_reason', 5),
    ('daily_activities', 9),
    ('daily_experiences', 6),
    ('general_experiences', 4),
    ('social_experiences', 7),
    ('drink_motives', 13),
    ('nondrink_motives', 13),
    ('nondrink_plans', 13)
]

for col,dumlength in dumlength_list:
    df[col] = np.where(pd.isnull(df[col]),df[col],df[col].astype(str))
    df[col] = df[col].str.split(pat='.',n=1).str[0]
    df[col] = df[col].str.pad(width = dumlength, side='left',fillchar='0')


# %%
#############################################
# Creating individual dummy variables based on dummy variable sets
#############################################
## First adding additional dummy columns that were not interpreted as numeric
## to dummy list
dumlength_list = dumlength_list + [('single_drink_consequences',33),
                                   ('first_drink_consequences',33),
                                   ('second_drink_consequences',33),
                                   ('nondrink_consequences',28),
                                   ('drink_expectancies',29),
                                   ('nondrink_expectancies',26)]

for col, dumlength in dumlength_list:
    for i in range(0,dumlength):
        df[col+'_'+str(i)] = df[col].str[i].astype(float)
    df.drop(col, axis=1, inplace=True)
print("""The above performance warnings can safely be ignored. I create a copy of the DF
      directly after to defrag it""")
## set DF to copy of itself at this point to reduce fragmentation
df = df.copy()
# %%
#############################################
# Splitting AM and PM versions into 2 different surveys
# Do data cleaning before this step
#############################################

## Splitting into the different survey types
# 4 different versions of AM survey
am_df = df.loc[df['Survey_agg']=='AM Survey'].copy()
am_df.drop('Survey_agg', axis=1, inplace=True)
# 3 different versions of PM survey
pm_df = df.loc[df['Survey_agg']=='PM Survey'].copy()
pm_df.drop('Survey_agg', axis=1, inplace=True)

## Dropping PM survey questions from AM DF
am_df.drop(['drink_plans',
        'substance',
        'dom',
        'warm',
        'drink_likely',
        'drink_quantity',
        'drink_urge',
        'nondrink_likely',
        'nondrink_quantity',
        'nondrink_urge',
        'nondrink_plan_other'], axis=1, inplace = True)

pm_dummies = [col for col in df if (col.startswith('daily_activities_') |
                                        col.startswith('daily_experiences_') |
                                        col.startswith('general_experiences_') |
                                        col.startswith('social_experiences_') |
                                        col.startswith('drink_motives_') |
                                        col.startswith('nondrink_motives_') |
                                        col.startswith('nondrink_plans_') |
                                        col.startswith('drink_expectancies_') |
                                        col.startswith('nondrink_expectancies_'))]

am_df.drop(pm_dummies, axis=1, inplace=True)

## Keeping only PM survey questions in PM DF
pm_keepcols = ['User',
        'Date/Time',
        'Date',
        'App Version',
        'happy',
        'nervous',
        'angry',
        'sad',
        'excited',
        'alert',
        'ashamed',
        'relaxed',
        'bored',
        'content',
        'stress',
        'drink_plans',
        'substance',
        'dom',
        'warm',
        'drink_likely',
        'drink_quantity',
        'drink_urge',
        'nondrink_likely',
        'nondrink_quantity',
        'nondrink_urge',
        'nondrink_plan_other',
        'PID'] + pm_dummies
pm_df = pm_df[pm_keepcols].copy()


# %%
########################################
## Constructing and cleaning outcome variables within AM survey
#########################################
# Drink True/False
am_df['drink_TF'] = np.where(am_df['drink_yesno'] =="Yes",
                             True,
                             np.where(am_df['drink_yesno']=="No",
                                      False,
                                      np.nan))

# Number of drinks
am_df['num_drinks'] = am_df[['single_drink_count','first_drink_count','second_drink_count']].sum(axis=1, min_count=1)

# There are 4 rows where someone input zero as their number of drinks - changing these to missing
am_df['num_drinks'] = np.where(am_df['drink_TF']==False,
                            0,
                            am_df['num_drinks'])

# Binge Drinking yes/no (1 SD above this person's average) - exclude zeros
# drinks_PID = am_df[['PID','num_drinks']].groupby('PID').agg(['mean','std'])
#drinks_PID.columns = drinks_PID.columns.map('_'.join)
# am_df = am_df.merge(drinks_PID, how='left', left_on='PID', right_index=True)
# am_df['binge_drink_TF'] = np.where(am_df['num_drinks'].notna(),np.where(am_df['num_drinks'] > am_df['num_drinks_mean']+am_df['num_drinks_std'],
#                                      True,
#                                      False),np.nan)
# Binge drinking, NIAAA definition (>= 4 drinks per episode for women, >= 5 drinks per episode for men)
## REVISIT THIS AND DEFINE AFTER BRINGING IN GENDER DATA
#am_df['drink_gt_45'] = np.where(am_df['num_drinks'].notna(),np.where(am_df['num_drinks'] >= 4.5, True, False), np.nan)

# %%
#####################
# Dropping duplicates
#####################
am_df.drop_duplicates(subset=['PID','Date'],keep='first', inplace=True)
pm_df.drop_duplicates(subset=['PID','Date'],keep='first', inplace=True)

# %%
#outputting files
am_df.to_csv(output_dir+'/am_data.csv', index=False)
pm_df.to_csv(output_dir+'/pm_data.csv', index=False)

print('CHEEARS data cleaning complete!')


# %%
"""
########################################
## Starting exploratory analysis in earnest
#########################################
## What level of missingness is there on the day-to-day level?
    # Average Length of Observation per person

obs_range = df[['PID','Date/Time']].groupby('PID').agg({'Date/Time':['min','max']})
obs_range['delta'] = obs_range['Date/Time','max'] - obs_range['Date/Time','min']
obs_range['num_days'] = obs_range['delta'].dt.days
obs_range['num_days'].agg(['mean','std','min','max'])
    # Average percent of days missing (across people), range, SD
gt_80_PIDs = obs_range.loc[obs_range['num_days'] >= 80]
gt_80_PIDs.columns = ['_'.join(col) for col in gt_80_PIDs.columns.values]
df_dedupe = df.drop_duplicates(['PID','Survey_agg','Date'])
surveys_by_PID = df_dedupe[['PID','Survey_agg','Date']].groupby(['PID','Survey_agg']).count().reset_index()
gt_80_PIDs_merge = gt_80_PIDs.merge(surveys_by_PID, how='left', left_index=True, right_on='PID')
gt_80_PIDs_merge['perc_complete'] = gt_80_PIDs_merge['Date'] / (gt_80_PIDs_merge['num_days_'] + 1)

gt_80_PIDs_merge.loc[gt_80_PIDs_merge['Survey_agg']=='AM Survey','perc_complete'].agg(['mean','std','min','max'])
gt_80_PIDs_merge.loc[gt_80_PIDs_merge['Survey_agg']=='PM Survey','perc_complete'].agg(['mean','std','min','max'])
gt_80_PIDs_merge.loc[gt_80_PIDs_merge['Survey_agg']=='Breathalyzer','perc_complete'].agg(['mean','std','min','max'])

## Distributions of outcome variables across nonmissing days?
    # Average percent of days drinking (across people), range, SD
am_df['drink10'] = np.where(am_df['drink_yesno'] == "Yes",1,
                            np.where(am_df['drink_yesno'] == "No",0,np.nan))
drink_PID = am_df[['PID','drink10']].groupby('PID').agg(['mean'])
drink_PID.agg(['mean','std','min','max'])
    # Average number of drinks (across people), range, SD
drinks_avg_PID = am_df[['PID','num_drinks']].groupby('PID').agg(['mean'])
drinks_avg_PID.agg(['mean','std','min','max'])
    # Average number of days binge drinking (across people), range, SD
bingedrink_PID = am_df[['PID','binge_drink_TF']].groupby('PID').agg(['mean'])
bingedrink_PID.agg(['mean','std','min','max'])

"""
