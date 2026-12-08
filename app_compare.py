import datetime
import hashlib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import BayesianRidge, Lasso, Ridge
from sklearn.preprocessing import StandardScaler
import streamlit as st

try:
  import japanize_matplotlib
except ImportError:
  pass

# ==============================================================================
# ★ ここにステップ1で発行した Google Apps Script (GAS) のURLを貼り付けてください
# ==============================================================================
GAS_WEBAPP_URL = "https://script.google.com/a/macros/stu.musashino-u.ac.jp/s/AKfycbwU8eS31ocrvBX-C5vbK-CsFRqJVLpYYySTWiQpLvs4VJ4cMmT79bTzUJraglKWT48/exec"

# フォールバック用のスプレッドシート直接読み込みURL
SPREADSHEET_URL = "https://docs.google.com/spreadsheets/d/1f_Xd7KpQ2od3_kw7aUM8jH12ZD8E_doww7VBA9MeUDc/export?format=csv&gid=857912218"

st.set_page_config(
    page_title="大学生向け メンタル不調・気分予測AI",
    page_icon="🧠",
    layout="wide",
)


# ==============================================================================
# セキュリティ（ハッシュ化）＆ GAS通信関数
# ==============================================================================
def make_anon_id(email: str) -> str:
  # メールアドレスを元に戻せない16桁の匿名IDに変換
  clean_email = email.strip().lower()
  return "user_" + hashlib.sha256(clean_email.encode("utf-8")).hexdigest()[:16]


def make_pass_hash(password: str) -> str:
  # パスワードをソルト付きでハッシュ化
  salted = "mental_app_salt_" + password
  return hashlib.sha256(salted.encode("utf-8")).hexdigest()


def fetch_users_from_gas():
  if not GAS_WEBAPP_URL.startswith("http"):
    return {}
  try:
    res = requests.get(
        GAS_WEBAPP_URL, params={"action": "get_users"}, timeout=10
    )
    rows = res.json()
    # 1行目はヘッダー [anon_id, pass_hash, created_at]
    return {row[0]: row[1] for row in rows[1:] if len(row) >= 2}
  except Exception:
    return {}


def register_user_to_gas(anon_id: str, pass_hash: str):
  if not GAS_WEBAPP_URL.startswith("http"):
    return "no_gas"
  now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
  payload = {
      "action": "register",
      "anon_id": anon_id,
      "pass_hash": pass_hash,
      "created_at": now_str,
  }
  res = requests.post(GAS_WEBAPP_URL, json=payload, timeout=10)
  return res.json().get("status", "error")


def save_record_to_gas(record_dict: dict):
  if not GAS_WEBAPP_URL.startswith("http"):
    return "no_gas"
  payload = {"action": "add_record", "record": record_dict}
  res = requests.post(GAS_WEBAPP_URL, json=payload, timeout=10)
  return res.json().get("status", "error")


# ==============================================================================
# ログイン・新規登録画面（未ログイン時はここでストップ）
# ==============================================================================
if "anon_id" not in st.session_state:
  st.session_state["anon_id"] = None

if st.session_state["anon_id"] is None:
  st.title("🧠 大学生向け メンタル不調・気分予報 AI")
  st.info(
      "🔒 プライバシー保護のため、入力されたメールアドレスとパスワードは暗号化（ハッシュ化）され、匿名IDとして管理されます。"
  )

  if not GAS_WEBAPP_URL.startswith("http"):
    st.warning(
        "⚠️ コード上部の `GAS_WEBAPP_URL` が未設定です。設定するまではお試しモード（デモログイン）のみ動作します。"
    )

  col_l, col_c, col_r = st.columns([1, 2, 1])
  with col_c:
    tab_login, tab_reg = st.tabs(["🔑 ログイン", "📝 新規アカウント登録"])

    with tab_login:
      login_email = st.text_input("メールアドレス", key="login_email")
      login_pass = st.text_input(
          "パスワード", type="password", key="login_pass"
      )
      if st.button("ログインする", use_container_width=True, type="primary"):
        if not login_email or not login_pass:
          st.error("メールアドレスとパスワードを入力してください。")
        elif not GAS_WEBAPP_URL.startswith("http"):
          # GAS未設定時のテスト用ログイン
          st.session_state["anon_id"] = make_anon_id(login_email)
          st.rerun()
        else:
          with st.spinner("認証情報を確認中..."):
            users_dict = fetch_users_from_gas()
            aid = make_anon_id(login_email)
            phash = make_pass_hash(login_pass)
            if aid in users_dict and users_dict[aid] == phash:
              st.session_state["anon_id"] = aid
              st.rerun()
            else:
              st.error("メールアドレスまたはパスワードが正しくありません。")

    with tab_reg:
      reg_email = st.text_input("メールアドレス", key="reg_email")
      reg_pass = st.text_input(
          "パスワード（6文字以上推奨）", type="password", key="reg_pass"
      )
      reg_pass2 = st.text_input(
          "パスワード（確認用）", type="password", key="reg_pass2"
      )
      if st.button("新規登録して始める", use_container_width=True):
        if not reg_email or not reg_pass:
          st.error("すべての項目を入力してください。")
        elif reg_pass != reg_pass2:
          st.error("確認用パスワードが一致しません。")
        elif not GAS_WEBAPP_URL.startswith("http"):
          st.error("GAS_WEBAPP_URL が設定されていないため登録できません。")
        else:
          with st.spinner("匿名IDを生成して登録中..."):
            aid = make_anon_id(reg_email)
            phash = make_pass_hash(reg_pass)
            status = register_user_to_gas(aid, phash)
            if status == "ok":
              st.success("✅ 登録が完了しました！ログインしました。")
              st.session_state["anon_id"] = aid
              st.rerun()
            elif status == "exists":
              st.warning(
                  "このメールアドレスはすでに登録されています。「ログイン」タブからログインしてください。"
              )
            else:
              st.error("登録に失敗しました。GASの設定を確認してください。")

  st.stop()


# ==============================================================================
# データ前処理＆パーソナライズ学習関数
# ==============================================================================
def rename_columns_safely(df_in):
  new_cols = {}
  for col in df_in.columns:
    c_str = str(col)
    if "タイムスタンプ" in c_str or "timestamp" in c_str.lower():
      new_cols[col] = "timestamp"
    elif "メールアドレス" in c_str or "user_id" in c_str.lower():
      new_cols[col] = "user_id"
    elif "食事" in c_str or "meal" in c_str.lower():
      new_cols[col] = "meal_count"
    elif "睡眠" in c_str or "sleep" in c_str.lower():
      new_cols[col] = "sleep_hours"
    elif "体調" in c_str or "health" in c_str.lower():
      new_cols[col] = "health_score"
    elif "気分" in c_str or "mood" in c_str.lower():
      new_cols[col] = "mood_score"
    elif "運動" in c_str or "exercise" in c_str.lower():
      new_cols[col] = "exercise_score"
    elif "授業" in c_str or "コマ" in c_str or "class" in c_str.lower():
      new_cols[col] = "class_count"
    elif "バイト" in c_str or "実働" in c_str or "work" in c_str.lower():
      new_cols[col] = "work_hours"
    elif "ありますか" in c_str or "has_task" in c_str.lower():
      new_cols[col] = "has_task"
    elif "達成" in c_str or "残量" in c_str or "unaccomplished" in c_str.lower():
      new_cols[col] = "task_unaccomplished_rate"
    elif "締め切り" in c_str or "締切" in c_str or "deadline" in c_str.lower():
      new_cols[col] = "task_deadline_days"
  return df_in.rename(columns=new_cols)


@st.cache_data(ttl=600)
def load_and_train(current_anon_id: str):
  df_raw = None
  # GAS経由で最新データを取得（キャッシュラグなし）
  if GAS_WEBAPP_URL.startswith("http"):
    try:
      res = requests.get(
          GAS_WEBAPP_URL, params={"action": "get_records"}, timeout=15
      )
      rows = res.json()
      if len(rows) > 1:
        df_raw = pd.DataFrame(rows[1:], columns=rows[0])
    except Exception:
      pass

  # GAS取得に失敗した場合はCSV URLから読み込み
  if df_raw is None:
    try:
      df_raw = pd.read_csv(SPREADSHEET_URL)
    except Exception:
      st.error("データの取得に失敗しました。")
      return None, None, None, 0

  df = rename_columns_safely(df_raw).copy()

  if "timestamp" in df.columns:
    df["datetime"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["datetime"])
    df["date"] = df["datetime"].dt.strftime("%Y-%m-%d")
  else:
    return None, None, None, 0

  df["user_id"] = (
      df["user_id"].fillna("user_unknown").astype(str)
      if "user_id" in df.columns
      else "user_default"
  )
  df = df.sort_values("datetime").drop_duplicates(
      subset=["user_id", "date"], keep="last"
  )

  numeric_cols = [
      "meal_count",
      "sleep_hours",
      "health_score",
      "mood_score",
      "exercise_score",
      "class_count",
      "work_hours",
      "task_unaccomplished_rate",
      "task_deadline_days",
  ]
  for col in numeric_cols:
    if col in df.columns:
      df[col] = pd.to_numeric(
          df[col].astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce"
      ).fillna(0)
    else:
      df[col] = 0.0

  if "has_task" in df.columns:
    df["has_task"] = (
        df["has_task"]
        .astype(str)
        .apply(lambda x: 1 if ("はい" in x or x.strip() == "1") else 0)
    )
  else:
    df["has_task"] = 0

  df["task_deadline_days"] = df["task_deadline_days"].replace(0, 999)
  df = df.fillna(0)

  # 過去気象データの取得（今日以前の日付まで）
  today_str = datetime.date.today().strftime("%Y-%m-%d")
  start_date = df["date"].min()
  end_date = min(df["date"].max(), today_str)

  weather_url = (
      f"https://archive-api.open-meteo.com/v1/archive?"
      f"latitude=35.6895&longitude=139.6917&"
      f"start_date={start_date}&end_date={end_date}&"
      f"daily=surface_pressure_mean,temperature_2m_max,relative_humidity_2m_mean&"
      f"timezone=Asia%2FTokyo"
  )

  try:
    res = requests.get(weather_url, timeout=10).json()
    df_weather = pd.DataFrame({
        "date": res["daily"]["time"],
        "pressure": res["daily"]["surface_pressure_mean"],
        "max_temp": res["daily"]["temperature_2m_max"],
        "humidity": res["daily"]["relative_humidity_2m_mean"],
    })
    df_weather["pressure_diff"] = (
        df_weather["pressure"].diff().fillna(0).round(1)
    )
    df = pd.merge(df, df_weather, on="date", how="left").fillna(0)
  except Exception:
    for w_col in ["pressure", "pressure_diff", "max_temp", "humidity"]:
      if w_col not in df.columns:
        df[w_col] = 0.0

  generic_features = [
      "health_score",
      "sleep_hours",
      "meal_count",
      "exercise_score",
      "class_count",
      "work_hours",
      "has_task",
      "task_unaccomplished_rate",
      "task_deadline_days",
      "pressure",
      "pressure_diff",
      "max_temp",
      "humidity",
  ]
  valid_features = [f for f in generic_features if f in df.columns]

  X = df[valid_features]
  y = df["mood_score"]

  # ★ 本人データの重み付け（ログイン中のユーザー自身の過去記録を5倍重視して学習）
  my_record_count = int((df["user_id"] == current_anon_id).sum())
  sample_weights = np.where(df["user_id"] == current_anon_id, 5.0, 1.0)

  # 線形モデル用に標準化スケーラーを学習
  scaler = StandardScaler()
  X_scaled = scaler.fit_transform(X)

  lgb_model = lgb.LGBMRegressor(
      n_estimators=100,
      learning_rate=0.05,
      max_depth=3,
      min_child_samples=1,
      random_state=42,
      verbose=-1,
  )
  lgb_model.fit(X, y, sample_weight=sample_weights)

  lasso_model = Lasso(alpha=0.1, random_state=42)
  lasso_model.fit(X_scaled, y, sample_weight=sample_weights)

  ridge_model = Ridge(alpha=1.0, random_state=42)
  ridge_model.fit(X_scaled, y, sample_weight=sample_weights)

  bayes_model = BayesianRidge()
  bayes_model.fit(X_scaled, y, sample_weight=sample_weights)

  models = {
      "LightGBM": (lgb_model, False),  # (モデル本体, 標準化が必要か)
      "ラッソ回帰 (Lasso)": (lasso_model, True),
      "リッジ回帰 (Ridge)": (ridge_model, True),
      "ベイズ線形回帰 (BayesianRidge)": (bayes_model, True),
  }

  return models, scaler, valid_features, my_record_count


current_user = st.session_state["anon_id"]
models, scaler, valid_features, my_record_count = load_and_train(current_user)

# ==============================================================================
# ヘッダー＆サイドバー
# ==============================================================================
top_col1, top_col2 = st.columns([4, 1])
with top_col1:
  st.title("🧠 メンタル不調・気分予報 AI（パーソナル比較版）")
  st.caption(
      f"ログインID: `{current_user}` ｜ あなたの蓄積データ数: **{my_record_count} 件**（あなたの記録を5倍重視してAIが学習中）"
  )
with top_col2:
  st.write("")
  if st.button("ログアウト", use_container_width=True):
    st.session_state["anon_id"] = None
    st.rerun()

st.sidebar.header("🤖 表示モデルの選択")
selected_models = st.sidebar.multiselect(
    "グラフに比較表示するモデルを選択",
    options=list(models.keys()) if models else [],
    default=list(models.keys()) if models else [],
)

st.sidebar.divider()
st.sidebar.header("📋 今後1週間の予定・コンディション")
user_health = st.sidebar.slider("平常時の体調スコア (0〜10)", 0, 10, 7)
user_sleep = st.sidebar.number_input("目標睡眠時間 (時間)", 0.0, 12.0, 6.5, step=0.5)
user_meal = st.sidebar.slider("食事・予定回数", 0, 5, 3)
user_exercise = st.sidebar.slider("運動スコア (0〜10)", 0, 10, 3)
user_class = st.sidebar.slider("1日の平均授業コマ数", 0, 6, 2)
user_work = st.sidebar.slider("1日のバイト時間 (時間)", 0, 10, 0)
has_task_bool = st.sidebar.checkbox("残っている課題・仕事がある", value=True)
has_task = 1 if has_task_bool else 0
user_task_rate = (
    st.sidebar.slider("課題の未達成度 (1:残り僅か 〜 10:未着手)", 1, 10, 5)
    if has_task_bool
    else 0
)


# ==============================================================================
# 天気予報取得
# ==============================================================================
# ==============================================================================
# 天気予報取得（タイムアウト延長・自動リトライ・フォールバック対応版）
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner="天気予報データを取得中...")
def _fetch_weather_forecast_cached():
  import time

  forecast_url = (
      "https://api.open-meteo.com/v1/forecast?"
      "latitude=35.6895&longitude=139.6917&"
      "daily=surface_pressure_mean,temperature_2m_max,relative_humidity_2m_mean&"
      "timezone=Asia%2FTokyo&forecast_days=8"
  )
  last_err = None
  for attempt in range(3):
    try:
      res = requests.get(forecast_url, timeout=25)
      res.raise_for_status()
      data = res.json()
      df_f = pd.DataFrame({
          "date": data["daily"]["time"],
          "pressure": data["daily"]["surface_pressure_mean"],
          "max_temp": data["daily"]["temperature_2m_max"],
          "humidity": data["daily"]["relative_humidity_2m_mean"],
      })
      df_f["pressure_diff"] = df_f["pressure"].diff().fillna(0).round(1)
      return df_f
    except Exception as e:
      last_err = e
      time.sleep(2)
  raise last_err


def get_weather_forecast():
  try:
    return _fetch_weather_forecast_cached()
  except Exception:
    st.warning(
        "⚠️ 天気予報APIの応答が混み合っているため、標準的な気象データ（1013 hPa・変化なし）で予測を表示しています。少し時間を置いて再読み込みしてください。"
    )
    today = datetime.date.today()
    dates = [
        (today + datetime.timedelta(days=i)).strftime("%Y-%m-%d")
        for i in range(8)
    ]
    return pd.DataFrame({
        "date": dates,
        "pressure": [1013.0] * 8,
        "pressure_diff": [0.0] * 8,
        "max_temp": [20.0] * 8,
        "humidity": [50.0] * 8,
    })


# ==============================================================================
# メインタブ：「1週間予報＆モデル比較」と「今日の結果を記録」
# ==============================================================================
tab_forecast, tab_record = st.tabs(
    ["📈 今後1週間の気分予報＆モデル比較", "📝 今日の実際の結果を記録する（AI学習用）"]
)

with tab_forecast:
  if models is not None:
    if not selected_models:
      st.warning("⚠️ サイドバーから少なくとも1つのモデルを選択してください。")
      st.stop()

    df_forecast = get_weather_forecast()

    weekly_results = []
    for i in range(1, 8):
      target_date = df_forecast.loc[i, "date"]
      w_pressure = df_forecast.loc[i, "pressure"]
      w_p_diff = df_forecast.loc[i, "pressure_diff"]
      w_temp = df_forecast.loc[i, "max_temp"]
      w_humidity = df_forecast.loc[i, "humidity"]

      input_data = {
          "health_score": user_health,
          "sleep_hours": user_sleep,
          "meal_count": user_meal,
          "exercise_score": user_exercise,
          "class_count": user_class,
          "work_hours": user_work,
          "has_task": has_task,
          "task_unaccomplished_rate": user_task_rate,
          "task_deadline_days": max(1, 7 - i),
          "pressure": w_pressure,
          "pressure_diff": w_p_diff,
          "max_temp": w_temp,
          "humidity": w_humidity,
      }

      input_df = pd.DataFrame([input_data])[valid_features]
      input_scaled = scaler.transform(input_df)

      row_dict = {
          "日付": target_date,
          "気圧(hPa)": w_pressure,
          "前日気圧差(hPa)": w_p_diff,
          "最高気温(℃)": w_temp,
          "湿度(%)": w_humidity,
      }

      for name, (m, need_scale) in models.items():
        X_in = input_scaled if need_scale else input_df
        pred_val = np.clip(m.predict(X_in)[0], 0, 10)
        row_dict[name] = round(float(pred_val), 1)

      weekly_results.append(row_dict)

    df_res = pd.DataFrame(weekly_results)
    primary_model = selected_models[0]

    def get_status_and_advice(score):
      if score < 4.0:
        return (
            "⚠️ 不調注意",
            "気圧変動や気温・湿度の影響により気分が沈みやすい日です。無理せず休息を優先してください。",
        )
      elif score < 6.0:
        return (
            "🟡 通常",
            "平常運転のコンディションです。マイペースに過ごしましょう。",
        )
      else:
        return (
            "🟢 好調",
            "良好なコンディションの予測です！集中したいタスクを進めましょう。",
        )

    tomorrow_score = df_res.loc[0, primary_model]
    tomorrow_status, _ = get_status_and_advice(tomorrow_score)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(f"明日の予測 ({primary_model})", f"{tomorrow_score} / 10.0")
    col2.metric("明日の前日気圧差(ΔP)", f"{df_res.loc[0, '前日気圧差(hPa)']} hPa")
    col3.metric("明日の予測湿度", f"{df_res.loc[0, '湿度(%)']} %")
    col4.metric("明日のコンディション", tomorrow_status)

    st.divider()
    st.subheader("📈 今後1週間の気分スコア & 気圧変化(ΔP) 推移")

    zoom_y = st.checkbox(
        "🔍 縦軸（気分スコア）を拡大してモデル間の差を強調する", value=True
    )

    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    ax2 = ax1.twinx()

    model_styles = {
        "LightGBM": {"color": "#1f77b4", "marker": "o", "linestyle": "-"},
        "ラッソ回帰 (Lasso)": {"color": "#d62728", "marker": "s", "linestyle": "--"},
        "リッジ回帰 (Ridge)": {"color": "#9467bd", "marker": "^", "linestyle": "-."},
        "ベイズ線形回帰 (BayesianRidge)": {
            "color": "#ff7f0e",
            "marker": "D",
            "linestyle": ":",
        },
    }

    for name in selected_models:
      style = model_styles.get(name, {"marker": "o"})
      ax1.plot(
          df_res["日付"],
          df_res[name],
          label=name,
          linewidth=2.5,
          **style,
      )

    ax1.set_ylabel("気分スコア", color="#1f77b4", fontsize=12)

    if zoom_y:
      y_min = df_res[selected_models].min().min()
      y_max = df_res[selected_models].max().max()
      margin = max(0.3, (y_max - y_min) * 0.3)
      ax1.set_ylim(max(0, y_min - margin), min(10.2, y_max + margin))
    else:
      ax1.set_ylim(-0.5, 10.5)

    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(selected_models),
        frameon=True,
        facecolor="white",
    )

    colors = ["#ff7f0e" if x < -3 else "#2ca02c" for x in df_res["前日気圧差(hPa)"]]
    ax2.bar(
        df_res["日付"],
        df_res["前日気圧差(hPa)"],
        alpha=0.18,
        color=colors,
        label="前日気圧差 ΔP (hPa)",
    )
    ax2.set_ylabel("前日気圧差 ΔP (hPa)", color="#2ca02c", fontsize=12)
    ax2.axhline(0, color="gray", linewidth=0.8, linestyle="--")

    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)

    plt.title("1週間のメンタルバイオリズム予報（モデル比較）", fontsize=14, pad=35)
    fig.tight_layout()
    st.pyplot(fig)

    st.subheader("📊 モデル別 予測気分スコア比較表")
    display_cols = ["日付", "前日気圧差(hPa)", "最高気温(℃)", "湿度(%)"] + selected_models
    st.dataframe(df_res[display_cols], use_container_width=True, hide_index=True)

with tab_record:
  st.subheader("📝 今日の実際の体調・気分を記録してAIに学習させる")
  st.write(
      "毎日の実績を記録すると、あなたの匿名IDに紐づいてスプレッドシートに保存され、次回以降の予測が**あなたの傾向に合わせて自動調整**されます。"
  )

  with st.form("daily_record_form"):
    r_col1, r_col2 = st.columns(2)
    with r_col1:
      rec_mood = st.slider(
          "★ 今日の【実際の気分スコア】 (0:最悪 〜 10:最高)", 0, 10, 7
      )
      rec_health = st.slider("今日の体調スコア (0:絶不調 〜 10:絶好調)", 0, 10, 7)
      rec_sleep = st.number_input("昨晩の睡眠時間 (時間)", 0.0, 15.0, 6.5, step=0.5)
      rec_meal = st.slider("今日の食事回数", 0, 5, 3)
      rec_exercise = st.slider("今日の運動スコア (0:無 〜 10:激しい)", 0, 10, 2)

    with r_col2:
      rec_class = st.slider("今日の授業コマ数", 0, 6, 2)
      rec_work = st.slider("今日のアルバイト時間 (時間)", 0, 12, 0)
      rec_has_task = st.checkbox("残っている課題・仕事がある", value=True)
      rec_task_rate = st.slider(
          "課題の未達成度 (1:残り僅か 〜 10:未着手)", 1, 10, 5
      )
      rec_deadline = st.number_input(
          "直近の締め切りは何日後？ (課題なしは999)", 0, 999, 3
      )

    submitted = st.form_submit_button(
        "💾 今日のデータを保存してAIを再学習させる",
        type="primary",
        use_container_width=True,
    )

    if submitted:
      if not GAS_WEBAPP_URL.startswith("http"):
        st.error(
            "⚠️ `GAS_WEBAPP_URL` が未設定のためスプレッドシートへ保存できません。"
        )
      else:
        with st.spinner("スプレッドシートへ保存＆AIモデルを再学習中..."):
          now_ts = datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S")
          record_payload = {
              "timestamp": now_ts,
              "user_id": current_user,  # 匿名IDを保存
              "meal_count": rec_meal,
              "sleep_hours": rec_sleep,
              "health_score": rec_health,
              "mood_score": rec_mood,
              "exercise_score": rec_exercise,
              "class_count": rec_class,
              "work_hours": rec_work,
              "has_task": 1 if rec_has_task else 0,
              "task_unaccomplished_rate": rec_task_rate if rec_has_task else 0,
              "task_deadline_days": rec_deadline if rec_has_task else 999,
          }
          res_status = save_record_to_gas(record_payload)
          if res_status == "ok":
            # キャッシュをクリアして即座に最新データで再学習を実行
            st.cache_data.clear()
            st.success(
                "✅ 今日の記録を保存し、あなたの最新データを含めてAIを再学習しました！「今後1週間の気分予報」タブで更新されたグラフを確認できます。"
            )
          else:
            st.error("保存中にエラーが発生しました。GASのURLと権限を確認してください。")
