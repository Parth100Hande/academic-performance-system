def add_features(df):

    # Map Participation (string → numeric)
    participation_map = {
        "Low": 0,
        "Medium": 1,
        "High": 2
    }

    df["ParticipationNumeric"] = df["Participation"].map(participation_map)

    # Academic Risk Index
    df["AcademicRiskIndex"] = (
        (100 - df["Attendance"]) * 0.4 +
        df["Backlogs"] * 30 +
        df["StressLevel"] * 6
    )

    # Engagement Score (USES numeric column)
    df["EngagementScore"] = df["Attendance"] * (df["ParticipationNumeric"] + 1)

    return df