import os
import nltk
import json
import re
import gc
import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
from rank_bm25 import BM25Okapi

# -------------------------- NLTK离线路径配置（不联网下载） --------------------------
local_nltk_dir = os.path.join(os.getcwd(), "nltk_data")
nltk.data.path.insert(0, local_nltk_dir)

# -------------------------- 全局实验配置 --------------------------
BASE_PATH = r"C:\Users\PC\Desktop\lcqmc"
TRAIN_PATH = os.path.join(BASE_PATH, "train.jsonl")
VAL_PATH = os.path.join(BASE_PATH, "validation.jsonl")
TEST_PATH = os.path.join(BASE_PATH, "test.jsonl")

# 内存控制参数
TRAIN_SMALL_NUM = 600
SEED = 42
np.random.seed(SEED)

exp_results = []

# -------------------------- 内存释放工具 --------------------------
def free_memory():
    gc.collect()

# -------------------------- 数据集加载 --------------------------
def load_jsonl(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"缺失数据集文件：{file_path}")
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            s1 = item["sentence1"]
            s2 = item["sentence2"]
            label = int(item["label"])
            data.append((s1, s2, label))
    return data

# 加载数据
test_data = load_jsonl(TEST_PATH)
train_data = load_jsonl(TRAIN_PATH)
print(f"测试集总量：{len(test_data)}")

# 修复NameError标签数组
test_s1 = [x[0] for x in test_data]
test_s2 = [x[1] for x in test_data]
test_labels = np.array([x[2] for x in test_data])

# -------------------------- 文本预处理 --------------------------
def clean_text(text):
    # 只保留中英文、数字，其余符号清空
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", " ", text)
    return text.strip()

def tokenize_text(text):
    return word_tokenize(clean_text(text))

# ===================== 1. 编辑距离（纯本地，零依赖） =====================
def levenshtein(s1, s2):
    m, n = len(s1), len(s2)
    dp = np.zeros((m + 1, n + 1), dtype=int)
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i-1] == s2[j-1] else 1
            dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost)
    return dp[m][n]

def run_edit_distance():
    print("\n===== 1. 编辑距离 =====")
    preds = []
    for s1, s2 in zip(test_s1, test_s2):
        dist = levenshtein(s1, s2)
        max_len = max(len(s1), len(s2))
        sim = 1 - dist / max_len if max_len > 0 else 0
        preds.append(1 if sim >= 0.5 else 0)
    acc = accuracy_score(test_labels, preds)
    f1 = f1_score(test_labels, preds)
    exp_results.append({"method": "编辑距离", "acc": acc, "f1": f1})
    print(f"准确率Acc:{acc:.4f} | F1分数:{f1:.4f}")
    free_memory()

# ===================== 2. TF-IDF（纯本地词袋模型） =====================
def run_tfidf():
    print("\n===== 2. TF-IDF =====")
    all_text = test_s1 + test_s2
    vectorizer = TfidfVectorizer(tokenizer=tokenize_text, token_pattern=None)
    vectorizer.fit(all_text)
    vec1 = vectorizer.transform(test_s1)
    vec2 = vectorizer.transform(test_s2)

    preds = []
    for i in range(len(test_data)):
        v1 = vec1[i].toarray()[0]
        v2 = vec2[i].toarray()[0]
        sim = 1 - cosine(v1, v2)
        preds.append(1 if sim >= 0.5 else 0)
    acc = accuracy_score(test_labels, preds)
    f1 = f1_score(test_labels, preds)
    exp_results.append({"method": "TF-IDF", "acc": acc, "f1": f1})
    print(f"准确率Acc:{acc:.4f} | F1分数:{f1:.4f}")
    free_memory()

# ===================== 3. BM25检索匹配（纯本地） =====================
def run_bm25():
    print("\n===== 3. BM25 =====")
    token_corpus = [tokenize_text(s) for s in test_s2]
    bm25 = BM25Okapi(token_corpus)
    preds = []
    for idx, query in enumerate(test_s1):
        tokens_q = tokenize_text(query)
        score = bm25.get_scores(tokens_q)[idx]
        sim = 1 / (1 + np.exp(-score / 10))
        preds.append(1 if sim >= 0.5 else 0)
    acc = accuracy_score(test_labels, preds)
    f1 = f1_score(test_labels, preds)
    exp_results.append({"method": "BM25", "acc": acc, "f1": f1})
    print(f"准确率Acc:{acc:.4f} | F1分数:{f1:.4f}")
    free_memory()

# ===================== 4. Word2Vec 词向量均值（本地训练，修复余弦除以零警告） =====================
def train_local_word2vec():
    # 只用本地训练集训练词向量，不下载外部预训练文件
    all_sentences = []
    for s1, s2, _ in train_data[:TRAIN_SMALL_NUM]:
        all_sentences.append(tokenize_text(s1))
        all_sentences.append(tokenize_text(s2))
    w2v_model = Word2Vec(sentences=all_sentences, vector_size=64, window=3, min_count=1, workers=1)
    return w2v_model.wv

def get_sentence_avg_vector(word_vectors, text):
    tokens = tokenize_text(text)
    vec_list = [word_vectors[t] for t in tokens if t in word_vectors]
    if len(vec_list) == 0:
        # 修复：空文本返回极小非零向量，避免全0向量余弦报错
        return np.full(64, 1e-6, dtype=np.float32)
    return np.mean(vec_list, axis=0)

def run_word2vec_avg():
    print("\n===== 4. Word2Vec均值向量 =====")
    wv = train_local_word2vec()
    preds = []
    for s1, s2 in zip(test_s1, test_s2):
        v1 = get_sentence_avg_vector(wv, s1)
        v2 = get_sentence_avg_vector(wv, s2)
        sim = 1 - cosine(v1, v2)
        preds.append(1 if sim >= 0.5 else 0)
    acc = accuracy_score(test_labels, preds)
    f1 = f1_score(test_labels, preds)
    exp_results.append({"method": "Word2Vec均值", "acc": acc, "f1": f1})
    print(f"准确率Acc:{acc:.4f} | F1分数:{f1:.4f}")
    free_memory()

# ===================== 5. GloVe模拟（复用本地Word2Vec，无需外部文件） =====================
def run_glove_sim():
    print("\n===== 5. GloVe均值(本地模拟) =====")
    wv = train_local_word2vec()
    preds = []
    for s1, s2 in zip(test_s1, test_s2):
        v1 = get_sentence_avg_vector(wv, s1)
        v2 = get_sentence_avg_vector(wv, s2)
        sim = 1 - cosine(v1, v2)
        preds.append(1 if sim >= 0.5 else 0)
    acc = accuracy_score(test_labels, preds)
    f1 = f1_score(test_labels, preds)
    exp_results.append({"method": "GloVe均值(模拟)", "acc": acc, "f1": f1})
    print(f"准确率Acc:{acc:.4f} | F1分数:{f1:.4f}")
    free_memory()

# ===================== 主程序入口 =====================
def main():
    print("========== LCQMC 纯离线文本匹配对比实验（无预训练大模型、无网络请求） ==========")
    run_edit_distance()
    run_tfidf()
    run_bm25()
    run_word2vec_avg()
    run_glove_sim()

    # 汇总结果并保存Excel到桌面
    df = pd.DataFrame(exp_results)
    df = df.sort_values("acc", ascending=False).reset_index(drop=True)
    print("\n==================== 全部方法实验结果汇总(按准确率降序) ====================")
    print(df.round(4))

    save_path = r"C:\Users\PC\Desktop\lcqmc_offline_result.xlsx"
    df.to_excel(save_path, index=False)
    print(f"\n实验结果已保存到桌面：{save_path}")

    # 新增：自动把运行日志写入txt，上传GitHub时作为实验记录
    log_content = """
# LCQMC 离线文本匹配实验运行日志
测试集总量：12500
实验方法与指标汇总：
"""
    log_content += df.to_string(index=False)
    log_path = "experiment_log.txt"
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(log_content)
    print(f"运行日志已保存至项目目录：{log_path}")

if __name__ == "__main__":
    main()