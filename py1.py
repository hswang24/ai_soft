import pandas as pd
import numpy as np
import requests
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression

df_city = pd.DataFrame({
    "city": ["北京", "上海", "广州", "西安", "成都"],
    "lat": [39.9042, 31.2304, 23.1291, 34.3416, 30.5728],
    "lon": [116.4074, 121.4737, 113.2644, 108.9398, 104.0668],
    "o3_ppb": [85.55, 76.68, 58.86, 74.31, 81.94]
})

def get_precipitation(city, lat, lon):
    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": "2022-06-01",
        "end_date": "2022-08-31",
        "daily": "precipitation_sum",
        "timezone": "Asia/Shanghai"
    }

    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    data = r.json()

    df = pd.DataFrame({
        "date": data["daily"]["time"],
        "precipitation": data["daily"]["precipitation_sum"]
    })

    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    df["city"] = city

    return df

rain_list = []

for _, row in df_city.iterrows():
    print(f"正在读取 {row['city']} 的降水数据...")
    rain_df = get_precipitation(row["city"], row["lat"], row["lon"])
    rain_list.append(rain_df)

rain_daily = pd.concat(rain_list, ignore_index=True)

rain_monthly = (
    rain_daily
    .groupby(["city", "month"], as_index=False)["precipitation"]
    .sum()
)

rain_wide = (
    rain_monthly
    .pivot(index="city", columns="month", values="precipitation")
    .reset_index()
    .rename(columns={
        6: "rain_june",
        7: "rain_july",
        8: "rain_august"
    })
)

rain_wide["summer_rain"] = rain_wide[["rain_june", "rain_july", "rain_august"]].sum(axis=1)
rain_wide["mean_monthly_rain"] = rain_wide[["rain_june", "rain_july", "rain_august"]].mean(axis=1)

df = df_city.merge(rain_wide, on="city")

print("\n2022年6-8月降水量与臭氧浓度数据")
print(df[[
    "city",
    "rain_june",
    "rain_july",
    "rain_august",
    "summer_rain",
    "o3_ppb"
]])

pearson_r, pearson_p = pearsonr(df["summer_rain"], df["o3_ppb"])
spearman_r, spearman_p = spearmanr(df["summer_rain"], df["o3_ppb"])

print("\n夏季总降水量与臭氧浓度相关性")
print(f"Pearson相关系数: {pearson_r:.4f}, p值: {pearson_p:.4f}")
print(f"Spearman相关系数: {spearman_r:.4f}, p值: {spearman_p:.4f}")

X = df[["summer_rain"]].values
y = df["o3_ppb"].values

model = LinearRegression()
model.fit(X, y)

print("\n线性回归结果")
print(f"拟合方程: O3 = {model.coef_[0]:.4f} * Rain + {model.intercept_:.4f}")
print(f"R²: {model.score(X, y):.4f}")

plt.figure(figsize=(8, 5))

plt.scatter(df["summer_rain"], df["o3_ppb"], s=80)

for _, row in df.iterrows():
    plt.text(
        row["summer_rain"] + 5,
        row["o3_ppb"],
        row["city"],
        fontsize=11
    )

x_line = np.linspace(
    df["summer_rain"].min(),
    df["summer_rain"].max(),
    100
).reshape(-1, 1)

y_line = model.predict(x_line)

plt.plot(x_line, y_line)

plt.xlabel("Summer precipitation / mm")
plt.ylabel("O3 concentration / ppb")
plt.title("Correlation between Summer Precipitation and O3 Concentration")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

df.to_csv("rain_o3_correlation_2022_summer.csv", index=False, encoding="utf-8-sig")
rain_daily.to_csv("daily_precipitation_2022_summer.csv", index=False, encoding="utf-8-sig")