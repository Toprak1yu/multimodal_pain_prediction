# Aziz Toprak Yılmaz 2300007113 Elif Naz Akdora 2300003761
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_demographics(file_path):
    survey_df = pd.read_excel(file_path)
    
    human_subject = survey_df['id'].nunique()
    print(f"All human subject: {human_subject}")
    print("\nGender Percent:")
    print(survey_df['Gender (Biological)'].value_counts())
    
    return survey_df

def visualize_pain_distribution(survey_df):
    pain_column = 'Rate the severity of your pain (Likert scale) [How severe is your pain now?]'
    
    plt.figure(figsize=(10, 6))
    ax = sns.countplot(data=survey_df, x=pain_column, palette="magma")
    
    plt.title('Target Variable Distribution: Pain Severity Levels')
    plt.xlabel('Reported Pain Severity')
    plt.ylabel('Count (Number of Subjects)')
    plt.grid(axis='y', alpha=0.3)
    
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}", 
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', fontsize=11, color='black', xytext=(0, 5),
                    textcoords='offset points')
        
    plt.savefig('true_pain_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    df = analyze_demographics('data/SURVEY DATA/survey_answers_en.xlsx')
    visualize_pain_distribution(df)