#############################
### HES A&E Data Analysis ###
#############################

######################################
### Section 1: Importing and Setup ###
######################################

# Importing Libraries for hangling paths and directories
import os
from pathlib import Path

# Importing Visualisation Libraries
import matplotlib.pyplot as plt
import seaborn as sns

# Importing Pandas
import pandas as pd

# Importing libraries for data analysis
from sklearn.feature_selection import mutual_info_classif, f_classif
from sklearn.preprocessing import OrdinalEncoder

# Defining input path
INPUT_DATA = "./HES_tidied/cleaned_artificial_hes_ae_2122.parquet"

# Defining results directory path
RESULTS_DIRECTORY = "./HES_Results/"
res_directory = Path(RESULTS_DIRECTORY)

# Preparing the results directory
os.makedirs(res_directory)

# Reading in the tidied parquet
tidied_df = pd.read_parquet(INPUT_DATA)

#######################################################
### Section 2: Defining X (High Consumer Threshold) ###
#######################################################

# Grouping and aggregating by the Patient (PSEUDO_HESID)
visit_counts = tidied_df.groupby("PSEUDO_HESID").size().reset_index(name="Visit_Count")

# Generating a histogram of aggregated visit counts
fig, ax = plt.subplots(constrained_layout=True)
ax = sns.histplot(visit_counts["Visit_Count"],color="#9D91DF",edgecolor="black")
ax.set_title('Visit Count Distribution')
fig.savefig(res_directory.joinpath("Visit_Count_Hist.png"))
plt.close(fig)

# Generating a histogram of aggregated visit counts (y-axis log scale)
fig, ax = plt.subplots(constrained_layout=True)
ax = sns.histplot(visit_counts["Visit_Count"],color="#9D91DF",edgecolor="black")
ax.set_yscale('log')
ax.set_title("Visit Count Distribution (y-axis Log Scale)")
fig.savefig(res_directory.joinpath("Visit_Count_Hist_Logy.png"))
plt.close(fig)

# To determine a reasonable value for the X high consumer threshold, percentiles for visit counts were examined
percentiles = [90, 95, 96, 97, 98, 99]
results = visit_counts['Visit_Count'].describe(percentiles=[p/100 for p in percentiles])
print("Visit Count Percentiles")
print(results)

# Saving the percentiles results
results.to_csv(res_directory.joinpath("visit_percentiles.csv"))

# Based on the visit count percentiles an X threshold to define a high consumer of 4 was selected.
# This places them in the top 1% of A&E users.
# Considering downstream cost of inervention/scaling to a national scale, a more extreme definition (top 1% vs top 5%) seems sensible

# Defining Threshold
X_threshold = 4

# Collecting PSEUDO_HESID for high consumers
high_consumers = visit_counts[visit_counts["Visit_Count"]>= X_threshold]["PSEUDO_HESID"]

# Creating a column to denote if a patient is a High Consumer (1:high, 0:low)
tidied_df["High Consumer"] = tidied_df["PSEUDO_HESID"].isin(high_consumers).astype(int)

# Reporting the number of high consumers
print(f" identified {len(high_consumers)} High Consumers out of {len(visit_counts)} total patients.")

#########################################
### Section 3: Analysing Demographics ###
#########################################

# Given the large number of features, I manually inspected the metadata to compile a smaller list of seemingly demographic related features
# Defining the target "High Consumer" column
y = tidied_df["High Consumer"]

# Defining the list of expected demographic related columns
demographic_cols = ["ARRIVALAGE_CALC","AT_GP_PRACTICE","AT_RESIDENCE","AT_TREATMENT","CANREG",
                    "CCG_GP_PRACTICE", "CCG_RESIDENCE","CCG_RESPONSIBILITY","CCG_TREATMENT",
                    "CR_GP_PRACTICE", "CR_RESIDENCE", "CR_TREATMENT","ETHNOS", "GORTREAT","GPPRAC",
                    "LSOA01", "LSOA11","MSOA01","MSOA11","NER_RESIDENCE","PCON_ONS","PCTCODE_HIS", 
                    "PCTTREAT","PROCODE3","PROCODET","PROVDIST","RESCTY_ONS","RESGOR_ONS","RESLADST_ONS","RESPCT_HIS",
                    "SEX","SITEDIST"]

# Preparing the demographic features dataset
X = tidied_df[demographic_cols]

# Splitting into categorical and numeric feature datasets
cat_features = X.select_dtypes(include=['category', 'object']).columns.tolist()
X_cat = X[cat_features].copy()

num_features = X.select_dtypes(include=['number']).columns.tolist()
X_num = X[num_features].copy()

# Ordinal encoding categorical features such that they will work with some sklearn analysis tools
encoder = OrdinalEncoder()
X_cat_encoded = encoder.fit_transform(X_cat)

### For a broad overview I calculated mutual information and f-scores for features ###

# Calculating mutual information and f-scores for categorical features and summarising results in a dataframe

# Calculate Mutual Information and F-Scores for Categorical columns
mi_cat = mutual_info_classif(X_cat_encoded, y, discrete_features=True, random_state=42) # mutual info with discrete_features=True as categorical
f_cat, p_cat = f_classif(X_cat_encoded, y) # Gives p value as well as F statistic

# Create Summary Table for Categorical Data
cat_results = pd.DataFrame({
    'Feature': cat_features,
    'Mutual_Info': mi_cat,
    'F-Score' : f_cat,
    'p' : p_cat,
    'Type': 'Categorical'
}).sort_values(by='Mutual_Info', ascending=False)

# Calculating Mutual Information and F-Scores for Numeric Columns
mi_num = mutual_info_classif(X_num, y, discrete_features=False, random_state=42) # mutual info with descrete_features=False as continuous/numeric
f_num, p_num = f_classif(X_num, y) # Gives p value as well as F statistic

# Create Summary Table for Numeric Data
num_results = pd.DataFrame({
    'Feature': num_features,
    'Mutual_Info': mi_num,
    'F-Score' : f_num,
    'p' : p_num,
    'Type': 'Numerical'
}).sort_values(by='Mutual_Info', ascending=False)

#Creating and saving a combined dataframe
mi_f_df = pd.concat([cat_results, num_results]).sort_values('Mutual_Info', ascending=False).copy() # Combining the categorical and numeric dataframes
mi_f_df.to_csv(res_directory.joinpath("MutualInfo_FScore_Summary.csv"))

# Generating a plot of mutual information results for demographic columns
fig, ax = plt.subplots(figsize=(10, 8),constrained_layout=True)
ax = sns.barplot(x='Mutual_Info', y='Feature', data=mi_f_df,color="#9BDE89",edgecolor="black")
ax.set_title('Mutual Information Demographic Feature Ranking')
fig.savefig(res_directory.joinpath("Mutual_Information.png"))
plt.close(fig)

# Generating a plot of F-score results for demographic columns
fig, ax = plt.subplots(figsize=(10, 8),constrained_layout=True)
ax = sns.barplot(x='F-Score', y='Feature', data=pd.concat([cat_results, num_results]).sort_values('F-Score', ascending=False),hue='p',edgecolor="black")
ax.set_title('F-Score Demographic Feature Ranking')
fig.savefig(res_directory.joinpath("F-Scores.png"))
plt.close(fig)

### Analysing specific features in more detail ###
### Focusing on obviously interpretable demographic features (Ethnicity, Age, Sex, Distance) ###

### Starting by analysing numeric features ###

# Generating a kde plot to compare PROVDIST distributions between high consumers and low consumers
fig, ax = plt.subplots(constrained_layout=True)
ax = sns.kdeplot(data=tidied_df,x="PROVDIST",hue="High Consumer",common_norm=False,fill=True,palette='mako',log_scale=True)
ax.set_title("PROVDIST Normalised Visit Count Distributions")
fig.savefig(res_directory.joinpath("PROVDIST_kde.png"))
plt.close(fig)

# Generating a kde plot to compare SITEDIST distributions between high consumers and low consumers
fig, ax = plt.subplots(constrained_layout=True)
ax = sns.kdeplot(data=tidied_df,x="SITEDIST",hue="High Consumer",common_norm=False,fill=True,palette='mako',log_scale=True)
ax.set_title("SITEDIST Normalised Visit Count Distributions")
fig.savefig(res_directory.joinpath("SITEDIST_kde.png"))
plt.close(fig)

# Generating a kde plot to compare ARRIVALAGE_CALC distributions between high consumers and low consumers
fig, ax = plt.subplots(constrained_layout=True)
ax = sns.kdeplot(data=tidied_df,x="ARRIVALAGE_CALC",hue="High Consumer",common_norm=False,fill=True,palette='mako')
ax.set_title("ARRIVALAGE_CALC Normalised Visit Count Distributions")
fig.savefig(res_directory.joinpath("AVERAGEAGE_CALC_kde.png"))
plt.close(fig)

### Analysing discrete categorical features ###
# Setting up a grouped ethnicity dataframe for plotting
ethnos_df = tidied_df.groupby("ETHNOS")["High Consumer"].value_counts(normalize=True).rename('Proportion of Visits').reset_index() # Getting normalised proportions of ethnicity with visit counts
ethnos_df["Percentage of Visits"] = ethnos_df["Proportion of Visits"] * 100 # Calculating percentages

ethnos_map = {"A":"British (White)", "B":"Irish (White)", "C": "Any Other White", "D": "White & Black Carribbean", "E":"White & Black African", "F":"White & Asian",
              "G":"Any Other Mixed", "H":"Indian","J":"Pakistani","K":"Bangladeshi","L":"Any Other Asian","M":"Carribbean","N":"African","P":"Any Other Black","R":"Chinese",
              "S":"Any Other","Z":"Not Stated","99":"Not Known"} # Mapping codes to actual ethnicities for claritiy 
ethnos_df["Ethnicity"] = ethnos_df["ETHNOS"].map(ethnos_map) # Mapping codes to actual ethnicities for claritiy 

ethnos_df = ethnos_df[ethnos_df["ETHNOS"] != "Unknown"] # Remove Unknowns Created in the cleaning phase
ethnos_df["ETHNOS"] = ethnos_df["ETHNOS"].cat.remove_categories("Unknown") # Remove the unknown category for plotting

# Generating a stacked bar to show both high and low consumer proportional visit counts
fig, ax = plt.subplots(figsize=(10, 6),constrained_layout=True)
ax = sns.histplot(data=ethnos_df,
            x="Ethnicity",hue="High Consumer",weights="Proportion of Visits",multiple='stack',
            edgecolor="black",linewidth=1.5,palette='Accent',shrink=0.8)
for spine in ax.spines.values():
    spine.set_linewidth(1.5)
ax.set_title("Proportion of Visits by Ethnicity")
plt.xticks(rotation=30,ha='right')
fig.savefig(res_directory.joinpath("Ethnicity_Stacked.png"))
plt.close(fig)

# Generating a bar plot to focus on just high consumers
fig, ax = plt.subplots(figsize=(5, 5),constrained_layout=True)
ax = sns.barplot(ethnos_df[ethnos_df["High Consumer"] == 1], x="Ethnicity",y="Percentage of Visits",color="#BEAED4",edgecolor="black",linewidth=1.5)
ax.set_title("Proportion of High Consumer Visits by Ethnicity")
plt.xticks(rotation=30,ha='right')
fig.savefig(res_directory.joinpath("Ethnicity_High_Only.png"))
plt.close(fig)

# Setting up a dataframe to perform the equivalent analysis for Sex
sex_df = tidied_df.groupby("SEX")["High Consumer"].value_counts(normalize=True).rename('Proportion of Visits').reset_index() # Getting normalised proportions of Sex with visit counts
sex_df["Percentage of Visits"] = sex_df["Proportion of Visits"] * 100 # Calculating percentages

sex_df = sex_df[sex_df["SEX"] != "Unknown"] # Removing unknowns created in the cleaning process
sex_df["SEX"] = sex_df["SEX"].cat.remove_categories("Unknown") # Removing the unknown category ahead of plotting

sex_map = {"0":"Not Known", "1":"Male","2":"Female","9":"Not Specified"} # Mapping codes to actual Sex
sex_df["Sex"] = sex_df["SEX"].map(sex_map) # Mapping codes to actual Sex

# Generating a stacked bar to show both high and low consumer proportional visit counts
fig, ax = plt.subplots(figsize=(10, 6),constrained_layout=True)
ax = sns.histplot(data=sex_df,
            x="Sex",hue="High Consumer",weights="Proportion of Visits",multiple='stack',
            edgecolor="black",linewidth=1.5,palette='Accent',shrink=0.8)
for spine in ax.spines.values():
    spine.set_linewidth(1.5)
ax.set_title("Proportion of Visits by Ethnicity")
fig.savefig(res_directory.joinpath("Gender_Stacked.png"))
plt.close(fig)

# Generating a bar plot to focus on just high consumers
fig, ax = plt.subplots(figsize=(5, 5),constrained_layout=True)
ax = sns.barplot(sex_df[sex_df["High Consumer"] == 1], x="Sex",y="Percentage of Visits",color="#BEAED4",edgecolor="black",linewidth=1.5)
ax.set_title("Proportion of High Consumer Visits by Sex")
fig.savefig(res_directory.joinpath("Gender_High_Only.png"))
plt.close(fig)
