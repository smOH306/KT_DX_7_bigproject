import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# ==============================================================================
# 1~4단계: 데이터 로드, 파생변수 생성, 점수화, 최종 점수 계산
# ==============================================================================
# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 데이터 로드
file_path = 'D:/Data/통합_데이터.csv'
df = pd.read_csv(file_path)

# 파생변수 생성
def minmax(series):
    if series.max() == series.min(): return pd.Series(0.5, index=series.index)
    return (series - series.min()) / (series.max() - series.min())
df['설치불가비율_확장'] = (df['주거지역']+df['상업지역']+df['공업지역']+df['교통지역']+df['공공시설지역']) / df['총면적']
df['설치가능면적'] = df['연안습지']+df['자연초지']+df['인공초지']+df['자연나지']+df['인공나지']
df['잠재발전량_지수'] = df['ghi_연간합계'] * df['설치가능면적']
df['고령비율'] = df['고령인구'] / df['전체인구']
df['사회경제적_지원필요성'] = (1 - minmax(df['연소득_평균(천원)'])) * minmax(df['고령비율'])
df['인구밀도'] = df['전체인구'] / df['총면적']
df['농지면적'] = df['논'] + df['밭']

# 점수화
score_cols = ['score_potential', 'score_unavailable', 'score_socioeconomic', 'score_popdensity', 'score_farmland', 'score_rural', 'score_culture']
df['score_potential'] = minmax(df['잠재발전량_지수'])
df['score_socioeconomic'] = minmax(df['사회경제적_지원필요성'])
df['score_farmland'] = minmax(df['농지면적'])
df['score_culture'] = minmax(df['문화시설_총합'])
df['score_rural'] = df['외곽지역']
df['score_unavailable'] = 1 - minmax(df['설치불가비율_확장'])
df['score_popdensity'] = 1 - minmax(df['인구밀도'])

# 최종 점수 계산
WEIGHTS = {'score_potential': 0.50, 'score_unavailable': 0.20, 'score_socioeconomic': 0.10, 'score_popdensity': 0.07, 'score_farmland': 0.05, 'score_rural': 0.05, 'score_culture': 0.03}
df['최종입지점수'] = sum(df[score_name] * weight for score_name, weight in WEIGHTS.items())

# ==============================================================================
# 5단계: 클러스터링으로 지역 그룹화
# ==============================================================================
X = df[score_cols].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
chosen_k = 4
kmeans = KMeans(n_clusters=chosen_k, random_state=42, n_init='auto').fit(X_scaled)
df['클러스터'] = kmeans.predict(X_scaled)

# ==============================================================================
# 6단계: 결과 해석 및 시각화
# ==============================================================================
# 등급 부여
grade_names = ['최우수', '우수', '주의', '탈락']
ranked_clusters = df.groupby('클러스터')['최종입지점수'].mean().sort_values(ascending=False)
label_map = {cluster_num: grade_name for cluster_num, grade_name in zip(ranked_clusters.index, grade_names)}
df['입지등급'] = df['클러스터'].map(label_map)

# PCA 시각화
pca = PCA(n_components=2).fit(X_scaled)
X_pca = pca.transform(X_scaled)
plt.figure(figsize=(12, 8))

# [수정] n_clusters -> n_colors 로 변경
palette = sns.color_palette("viridis_r", n_colors=chosen_k)

sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=df['입지등급'],
                hue_order=grade_names, s=100, alpha=0.8, palette=palette)
plt.title(f'햇빛연금 입지 클러스터링 결과 (k={chosen_k})', fontsize=16)
plt.xlabel(f'주성분 1 ({pca.explained_variance_ratio_[0]:.1%} 설명)')
plt.ylabel(f'주성분 2 ({pca.explained_variance_ratio_[1]:.1%} 설명)')
plt.legend(title='입지 등급', bbox_to_anchor=(1.02, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# 레이더 차트 시각화
centers_df = pd.DataFrame(kmeans.cluster_centers_, columns=score_cols)
centers_df['입지등급'] = centers_df.index.map(label_map)
centers_df = centers_df.set_index('입지등급').reindex(grade_names)
labels = centers_df.columns
num_vars = len(labels)
angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist() + [0]
fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(polar=True))
for i, (grade, row) in enumerate(centers_df.iterrows()):
    values = row.values.tolist() + row.values.tolist()[:1]
    ax.plot(angles, values, label=grade, linewidth=2)
    ax.fill(angles, values, alpha=0.1)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels, size=12)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
plt.title(f'등급별 입지 특성 레이더 차트 (k={chosen_k})', size=20, y=1.1)
plt.show()

# 최종 결과 요약
print("\n" + "="*50 + "\n📊 최종 분석 결과 요약\n" + "="*50)
print(f"\n[ 등급별 지역 분포 (k={chosen_k}) ]")
print(df['입지등급'].value_counts().reindex(grade_names))
print("\n[ 🏆 상위 15개 지역 ]")
top_15 = df[['시도','시군구','최종입지점수','입지등급']].sort_values('최종입지점수', ascending=False).head(15)
top_15.reset_index(drop=True, inplace=True)
for i, row in top_15.iterrows():
    print(f"{i+1:2d}위 | {row['시도']} {row['시군구']:<10s} | {row['입지등급']:<4s} | 점수: {row['최종입지점수']:.3f}")
print(f"\n[ 등급별 평균 점수 (k={chosen_k}) ]")
grade_stats = df.groupby('입지등급')['최종입지점수'].agg(['count', 'mean']).round(3)
grade_stats.columns = ['지역 수', '평균 점수']
print(grade_stats.reindex(grade_names))
print("="*50)