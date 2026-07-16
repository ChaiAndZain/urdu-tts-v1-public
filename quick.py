import pandas as pd
import os
import json

df = pd.read_csv("combined_records.csv")

# making a column ["audio_files"] with "audio_{n}.wav". where n is the "id" column from df
df["audio_files"] = df["number"].apply(lambda x: f"audio_{x}.wav")
df.drop(columns=["number", "filename"], inplace=True)

df.to_csv("others/records.csv", index=False)