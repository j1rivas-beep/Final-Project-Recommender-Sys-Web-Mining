

import pandas as pd
import json
import requests
from itertools import islice

base_url = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/"


def load_data(url, n=100000):
    with requests.get(url, stream=True) as response:
        response.raise_for_status()
        data = [
            json.loads(line)
            for line in islice(response.iter_lines(), n)#only reads n lines
        ]

    return pd.DataFrame(data)


def load_amazon(category, n=100000):

    df = load_data(
        base_url + f"review_categories/{category}.jsonl", n #loads user data into df
    )

    df2 = load_data(
        base_url + f"meta_categories/meta_{category}.jsonl", n #loads meta data into df2
    )

    return df, df2

#Example

#from load_data import load_amazon

df, df2 = load_amazon("Clothing_Shoes_and_Jewelry", n=100000)


#options
# "All_Beauty"
# "Amazon_Fashion"
# "Appliances"
# "Arts_Crafts_and_Sewing"
# "Automotive"
# "Baby_Products"
# "Beauty_and_Personal_Care"
# "Books"
# "CDs_and_Vinyl"
# "Cell_Phones_and_Accessories"
# "Clothing_Shoes_and_Jewelry"
# "Digital_Music"
# "Electronics"
# "Gift_Cards"
# "Grocery_and_Gourmet_Food"
# "Handmade_Products"
# "Health_and_Household"
# "Health_and_Personal_Care"
# "Home_and_Kitchen"
# "Industrial_and_Scientific"
# "Kindle_Store"
# "Magazine_Subscriptions"
# "Movies_and_TV"
# "Musical_Instruments"
# "Office_Products"
# "Patio_Lawn_and_Garden"
# "Pet_Supplies"
# "Software"
# "Sports_and_Outdoors"
# "Subscription_Boxes"
# "Tools_and_Home_Improvement"
# "Toys_and_Games"
# "Video_Games"
# "Unknown"

df.columns

df["helpful_vote"].describe()

df["helpful_vote"].value_counts().head(10)

df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
# df = df[df["timestamp"].dt.year > 2019]
# if we filter for 2019 onward then we are only keeping the newest reviews that havent had time to get votes yet
# changing this to grab 2014 up to a year before the newest review (before 2014 there arent many reviews and the last year hasnt had time to collect votes), i added this to the notebook too
cutoff = df["timestamp"].max() - pd.DateOffset(years=1)
df = df[(df["timestamp"] >= "2014-01-01") & (df["timestamp"] < cutoff)]

blank_reviews = df[
    df["text"].isnull() |
    (df["text"].str.strip() == "")
]

print("Number of blank reviews:", len(blank_reviews))

df["review_length"] = df["text"].str.split().str.len()

df["review_length"].value_counts()
