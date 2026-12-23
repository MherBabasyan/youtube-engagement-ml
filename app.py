from pathlib import Path
import json
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="YouTube • Դիտողների արձագանքները", page_icon=":material/play_circle:", layout="wide")


@st.cache_data
def load():
    def table(name):
        return pd.read_csv(ROOT / "results" / f"{name}.csv", keep_default_na=False)

    def records(name):
        return json.loads((ROOT / "data" / f"{name}.json").read_text(encoding="utf-8-sig"))

    videos = table("model_table")
    titles = {v["video_id"]: v["title"] for v in records("videos")}
    videos.insert(1, "title", videos.video_id.map(titles))
    comments = {v["video_id"]: v for v in records("comments")}
    return (videos.set_index("video_id"), table("binary_predictions").set_index("video_id"),
            table("topic_predictions").set_index("video_id"), comments,
            table("leaderboard"), table("topic_metrics"))


videos, binary, topics, comments, scores, metrics = load()
names = dict(Comedy="Հումոր", Cooking="Խոհարարություն", Football="Ֆուտբոլ",
             Gaming="Տեսախաղեր", Music="Երաժշտություն")


def pick(ids, key):
    def label(i):
        row = videos.loc[i]
        return f"{row.handle} · {row.title} · {i}"
    return st.selectbox("Տեսանյութի վերնագիր, ալիք կամ ID", ids.tolist(), format_func=label, key=key)


st.caption("YOUTUBE   /   ՏՎՅԱԼՆԵՐԻ ՎԵՐԼՈՒԾՈՒԹՅՈՒՆ")
st.title("Ինչպե՞ս են արձագանքում դիտողները")
overview, compare, predict, discussion = st.tabs([
    "Տեսանյութեր", "Մոդելների համեմատություն", "Հավանումների կանխատեսում", "Մեկնաբանություններ"])

with overview:
    a, b, c = st.columns(3)
    choice = a.multiselect("Թեմա", list(names), format_func=names.get, placeholder="Բոլոր թեմաները")
    df = videos[videos.topic.isin(choice or list(names))]
    channel = b.selectbox("Ալիք", ["Բոլորը"] + sorted(df.handle.unique()))
    if channel != "Բոլորը":
        df = df[df.handle == channel]
    query = c.text_input("Որոնում վերնագրում").strip()
    df = df[df.title.str.contains(query, case=False, regex=False, na=False)]
    if df.empty:
        st.info("Այս պայմաններով տեսանյութ չկա։ Փոխիր որոնման բառը կամ ֆիլտրերը։")
    else:
        for col, (label, value) in zip(st.columns(4), [
            ("Տեսանյութեր", f"{len(df):,}"), ("Ալիքներ", df.handle.nunique()),
            ("Դիտումներ", f"{df.viewCount.sum():,}"), ("Հավանումների միջին բաժին", f"{df.like_pct.mean():.2f}%")]):
            col.metric(label, value, border=True)
        left, right = st.columns(2)
        groups = df.groupby(df.topic.map(names))
        with left.container(border=True):
            st.subheader("Հավանումներ 100 դիտման հաշվով")
            st.bar_chart(groups.like_pct.mean().rename("Միջին"), color="#D63D51", height=265,
                         alt="Ընտրված տեսանյութերի հավանումների միջին տոկոսն ըստ թեմայի")
        with right.container(border=True):
            st.subheader("Տեսանյութերի քանակ")
            st.bar_chart(groups.size().rename("Քանակ"), color="#247F86", height=265,
                         alt="Ընտրված տեսանյութերի քանակն ըստ թեմայի")
        full = st.toggle("Ցույց տալ բոլոր հատկանիշները")
        view = df if full else df[["title","handle","topic","viewCount","likeCount","like_pct","url"]]
        st.dataframe(view, hide_index=not full, alt="Ընտրված տեսանյութերի տվյալները",
                     column_config={"url": st.column_config.LinkColumn("YouTube", display_text="Բացել"),
                                    "like_pct": st.column_config.NumberColumn("Հավանումներ (%)", format="%.2f")})
        st.download_button("Ներբեռնել ընտրված տվյալները", df.to_csv().encode("utf-8-sig"), "videos.csv", "text/csv")

with compare:
    st.subheader("Ո՞ր մոդելն է ավելի լավ տարբերակում դասերը")
    st.caption("Ստուգիչ 15 ալիքները չեն մասնակցել ուսուցմանը։ Բոլոր գնահատականները 0-ից 1 միջակայքում են։")
    task = st.radio("Խնդիր", ["Հավանումների 1% շեմ", "Թեմայի ճանաչում"], horizontal=True)
    if task.startswith("Հ"):
        data = scores.set_index("model")[["test_auc","test_acc","balanced","specificity","recall","F1"]]
        st.info("Նույնիսկ բոլոր 697 տեսանյութերին դաս 1 տալով՝ ստանում ենք 85.22% ճշտություն։ Balanced accuracy-ն հավասար կշիռ է տալիս երկու դասերին։")
    else:
        data = metrics[metrics.split == "test"].set_index("model")[["accuracy","macro_F1","macro_auc","balanced"]]
    metric = st.selectbox("Համեմատման չափանիշ", data.columns.tolist())
    data = data.sort_values(metric, ascending=False)
    st.bar_chart(data[metric], horizontal=True, sort=False, height=525, color="#247F86",
                 alt=f"{metric} չափանիշով առաջինը {data.index[0]} մոդելն է")
    st.dataframe(data.round(4), alt="Մոդելների ստուգիչ արդյունքները")

with predict:
    st.subheader("Կհասնի՞ տեսանյութը 1% հավանումների")
    st.caption("Այստեղ օգտագործվում են ստուգիչ տեսանյութերի համար նախապես հաշվարկված գնահատականները։")
    test = binary[binary.split == "test"]
    model = st.selectbox("Մոդել", scores.model.tolist())
    cut = st.slider("Դաս 1 ընտրելու շեմ", 0.0, 1.0, 0.5, 0.005, format="%.3f")
    vid = pick(test.index, "binary")
    p = test.at[vid, model]
    actual = videos.at[vid, "like_pct"]
    a,b,c = st.columns(3)
    a.metric("Մոդելի գնահատական", f"{p:.3f}", border=True)
    b.metric("Կանխատեսում", "Առնվազն 1%" if p >= cut else "1%-ից քիչ", border=True)
    c.metric("Իրական բաժին", f"{actual:.3f}%", border=True)
    st.link_button("Դիտել YouTube-ում", videos.at[vid, "url"])
    truth = videos.loc[test.index, "l_v_dummy"].astype(bool)
    pred = test[model] >= cut
    st.subheader("Շեմի ազդեցությունը բոլոր ստուգիչ տեսանյութերի վրա")
    st.write(f"1%-ից ցածր խմբում ճիշտ է ճանաչվել {(~pred & ~truth).sum()} տեսանյութ՝ {(~truth).sum()}-ից։ "
             f"Մյուս խմբում՝ {(pred & truth).sum()} տեսանյութ՝ {truth.sum()}-ից։")

with discussion:
    st.subheader("Ի՞նչ թեմա են հուշում մեկնաբանությունները")
    st.caption(f"Մեկնաբանություններ են մշակվել {len(comments)} տեսանյութի համար։ Ստորև կարող ես փորձել ստուգիչ խմբի օրինակները։")
    source = st.radio("Մոդելի մուտք", ["Words","Emoji","Words + emoji"], horizontal=True,
                      format_func={"Words":"Բառեր","Emoji":"Էմոջիներ","Words + emoji":"Երկուսը միասին"}.get)
    vid = pick(topics.index[topics.split == "test"], "topic")
    row = topics.loc[vid]
    probs = pd.Series({label: row[f"{source}__{key}"] for key,label in names.items()})
    sample = comments[vid]
    a,b,c = st.columns(3)
    a.metric("Կանխատեսում", probs.idxmax(), border=True)
    b.metric("Իրական թեմա", names[row.topic], border=True)
    c.metric("Մեկնաբանություններ", sample["n_raw"], border=True)
    st.bar_chart((100*probs).rename("Հավանականություն (%)"), color="#247F86", height=245,
                 alt=f"Ամենահավանական թեման՝ {probs.idxmax()}")
    for col, key, label in zip(st.columns(2), ["words","icons"], ["Հաճախ հանդիպող բառեր","Էմոջիներ"]):
        col.subheader(label)
        counts = pd.Series(sample[key], dtype=int).nlargest(10)
        if key == "icons":
            counts.index = ["".join(chr(int(x,16)) for x in code.split("_")[1:]) for code in counts.index]
        if counts.empty:
            col.caption("Տվյալներ չկան")
        else:
            col.dataframe(counts.rename("Քանակ"), alt=label)
