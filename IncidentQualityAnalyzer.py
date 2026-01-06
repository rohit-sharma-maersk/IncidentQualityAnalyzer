import pandas as pd
import numpy as np
from textblob import TextBlob
import re
import matplotlib.pyplot as plt

inc_data_filepath = "data/IncidentsSince1Nov25.xlsx"
score_filepath = "output/IncidentsSince1Nov25.csv"
incident_id = 'ID'
notes = 'Close notes'


def preprocess_text(text):
    """Clean and preprocess the text"""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()


def analyze_word_count(text):
    """Analyze quality based on word count"""
    words = len(text.split())
    if words < 10:
        return 1  # Poor
    elif words < 20:
        return 2  # Fair
    elif words < 30:
        return 3  # Good
    elif words < 40:
        return 4  # Very Good
    else:
        return 5  # Excellent


def calculate_overall_quality(word_count_score, root_cause_score, action_score):
    """Calculate overall quality using weighted average and statistical normalization"""
    # Check for NaN inputs and handle them
    if any(pd.isna(val) for val in [word_count_score, root_cause_score, action_score]):
        return 1.0  # Return minimum score for invalid data

    # Assign weights
    weights = {'word_count': 0.3, 'root_cause': 0.4, 'action': 0.3}

    # Calculate weighted score
    weighted_score = (
            word_count_score * weights['word_count'] +
            root_cause_score * weights['root_cause'] +
            action_score * weights['action']
    )

    # Handle edge case: if weighted_score is NaN or infinite
    if pd.isna(weighted_score) or not np.isfinite(weighted_score):
        return 1.0

    # Simple linear scaling to 1-5 range (avoiding stats.zscore issues)
    # Since individual scores are 1-5, weighted score will be in range 1-5
    normalized_score = max(1.0, min(5.0, weighted_score))

    return round(normalized_score, 2)


def generate_summary_report(statistical_data):
    """Generate statistical summary report"""
    statistical_summary = {
        'average_quality': statistical_data['overall_quality'].mean(),
        'median_quality': statistical_data['overall_quality'].median(),
        'std_dev': statistical_data['overall_quality'].std(),
        'quality_distribution': statistical_data['overall_quality'].value_counts().to_dict()
    }
    return statistical_summary


class IncidentQualityAnalyzer:
    def __init__(self):
        # Define keywords for root cause and action taken analysis
        self.root_cause_keywords = ['cause', 'reason', 'source', 'origin', 'trigger', 'due to', 'because',
                                    'as a result of', 'resulted from',
                                    'led to', 'was caused by', 'stemmed from', 'was triggered by',
                                    'was the consequence of', 'attributed to',
                                    'linked to', 'can be traced to', 'rooted in', 'analysis showed',
                                    'investigation revealed', 'identified the cause',
                                    'found that', 'determined that', 'confirmed that', 'pinpointed the issue']
        self.action_keywords = ['resolved', 'fixed', 'repaired', 'corrected', 'addressed', 'mitigated', 'eliminated',
                                'restored', 'recovered',
                                'cleared', 'terminated', 'rolled back', 'rebooted', 'restarted', 'implemented',
                                'applied', 'deployed', 'executed',
                                'installed', 'configured', 'updated', 'upgraded', 'patched', 'enabled', 'disabled',
                                'tuned', 'integrated', 'documented',
                                'reviewed', 'approved', 'audited', 'verified', 'validated', 'logged', 'recorded',
                                'notified', 'escalated', 'communicated',
                                'scheduled', 'tracked', 'investigated', 'analyzed', 'diagnosed', 'inspected', 'traced',
                                'monitored', 'detected',
                                'identified', 'isolated', 'simulated', 'tested', 'reproduced', 'prevented', 'automated',
                                'refactored', 'hardened',
                                'secured', 'trained', 'educated', 'enhanced', 'improved', 'optimized', 'reengineered',
                                'reassessed']

    def analyze_root_cause(self, text):
        """Analyze quality of root cause explanation"""
        score = 0
        words = text.split()
        word_count = len(words)

        # Check for root cause keywords
        keyword_count = sum(1 for word in self.root_cause_keywords if word in text.lower())
        if keyword_count > 0:
            score += 2

        # Check length and detail
        if word_count > 15:
            score += 2

        # Sentiment analysis for clarity
        blob = TextBlob(text)
        if blob.sentiment.polarity > 0.1:  # Positive clarity
            score += 1

        return min(5, max(1, score))

    def analyze_action_taken(self, text):
        """Analyze quality of action taken description"""
        score = 0
        words = text.split()
        word_count = len(words)

        # Check for action keywords
        keyword_count = sum(1 for word in self.action_keywords if word in text.lower())
        if keyword_count > 0:
            score += 2

        # Check length and detail
        if word_count > 10:
            score += 2

        # Check for specific numbers or technical terms
        if any(word.isdigit() or len(word) > 8 for word in words):
            score += 1

        return min(5, max(1, score))

    def analyze_incidents(self, incidents_notes):
        """Analyze multiple incident notes"""
        results = []

        if not list(incidents_notes.values()):
            print("No notes to analyze")
            return pd.DataFrame()

        for i, (ID, note) in enumerate(incidents_notes.items()):
            try:
                # Skip invalid notes
                if pd.isna(note) or str(note).strip() == '' or str(note).lower() == 'nan':
                    continue

                cleaned_text = preprocess_text(str(note))

                # Individual component scores
                word_count_score = analyze_word_count(cleaned_text)
                root_cause_score = self.analyze_root_cause(cleaned_text)
                action_score = self.analyze_action_taken(cleaned_text)

                # Overall quality score with error handling
                overall_score = calculate_overall_quality(
                    word_count_score, root_cause_score, action_score
                )

                results.append({
                    'id': str(ID),
                    'closing_note': str(note),
                    'word_count_score': word_count_score,
                    'root_cause_score': root_cause_score,
                    'action_score': action_score,
                    'overall_quality': overall_score
                })

            except Exception as processingError:
                print(f"Error processing note {i}: {processingError}")
                # print(f"Note content: {note}")
                continue

        return pd.DataFrame(results)


# Example usage and main execution
if __name__ == "__main__":
    print("\n=== Testing with Excel File ===")

    try:
        # Load Excel data
        df = pd.read_excel(inc_data_filepath)

        # Debug: Check what we have
        print(f"Total rows in Excel: {len(df)}")
        print(f"Columns in Excel: {df.columns.tolist()}")

        incidents_notes_dict = {}
        for index, row in df.iterrows():
            incidents_notes_dict[row[incident_id]] = row[notes]

        # Initialize analyzer
        analyzer = IncidentQualityAnalyzer()

        # Analyze incidents
        results_df = analyzer.analyze_incidents(incidents_notes_dict)
        print("Analysis done")

        # Incident quality report save to file
        results_df.to_csv(score_filepath, index=False)
        print("Score file created")

        # Generate summary report
        summary = generate_summary_report(results_df)

        print("\nStatistical Summary:")
        for key, value in summary.items():
            print(f"{key}: {value}")

        # Optional: Visualize quality distribution (commented out to avoid display issues)
        plt.figure(figsize=(8, 6))
        results_df['overall_quality'].hist(bins=5)
        plt.title('Distribution of Quality Scores')
        plt.xlabel('Quality Score (1-5)')
        plt.ylabel('Frequency')
        plt.show()

    except FileNotFoundError:
        print("Excel file not found.")
        print("Please ensure the file exists in the current directory.")
    except Exception as e:
        print(f"Error reading Excel file: {e}")
