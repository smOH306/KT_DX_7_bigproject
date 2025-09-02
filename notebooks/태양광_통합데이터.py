import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# 한글 폰트 설정 (윈도우 기준)
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 1. 데이터 불러오기
df = pd.read_csv('D:/Data/통합_데이터.csv')

# 2. 파생변수 생성
df['설치불가비율'] = (df['주거지역'] + df['상업지역'] + df['공업지역'] + df['교통지역']) / df['총면적']
df['설치가능면적'] = df['연안습지'] + df['자연초지'] + df['인공초지'] + df['자연나지'] + df['인공나지']
df['인구밀도'] = df['전체인구'] / df['총면적']
df['고령비율'] = df['고령인구'] / df['전체인구']
df['농지면적'] = df['논'] + df['밭']

def minmax(series):
    return (series - series.min()) / (series.max() - series.min())

# ------------------------
# 3. 가중치(총합=1) 설정
# ------------------------
WEIGHTS = {
    'score_ghi':        0.25,  # 태양광 발전(연간일사량)
    'score_elevation':  0.08,  # 고도(중간값)
    'score_possible':   0.10,  # 설치가능면적
    'score_farmland':   0.07,  # 농지면적
    'score_rural':      0.06,  # 외곽지역
    'score_cleanness':  0.03,  # 종합청렴도
    'score_unavailable':0.13,  # 설치불가비율(역)
    'score_popdensity': 0.08,  # 인구밀도(역)
    'score_elderratio': 0.04,  # 고령비율(역)
    'score_culture':    0.08,  # 문화시설(많을수록 유리)
    'score_income':     0.08,  # 연소득(적을수록 유리)
}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-6, "가중치 총합은 반드시 1이어야 합니다."

# ------------------------
# 4. 점수 산정(정규화 및 가중치)
# ------------------------

# 발전/입지(높을수록 좋음)
df['score_ghi']         = minmax(df['ghi_연간합계'])
df['score_elevation']   = minmax(df['고도(중간값)'])
df['score_possible']    = minmax(df['설치가능면적'])
df['score_farmland']    = minmax(df['농지면적'])
df['score_rural']       = df['외곽지역']
df['score_cleanness']   = minmax(df['종합청렴도'])

# 제약(낮을수록 좋음)
df['score_unavailable'] = 1 - minmax(df['설치불가비율'])
df['score_popdensity']  = 1 - minmax(df['인구밀도'])
df['score_elderratio']  = 1 - minmax(df['고령비율'])

# 정책방향: 문화시설 많을수록 유리, 연소득은 적을수록 유리
df['score_culture']     = minmax(df['문화시설_총합'])           # 많을수록 점수↑
df['score_income']      = 1 - minmax(df['연소득_평균(천원)'])   # 적을수록 점수↑

# ------------------------
# 5. 최종 점수(가중합) 계산
# ------------------------
df['최종입지점수'] = (
    df['score_ghi']        * WEIGHTS['score_ghi'] +
    df['score_elevation']  * WEIGHTS['score_elevation'] +
    df['score_possible']   * WEIGHTS['score_possible'] +
    df['score_farmland']   * WEIGHTS['score_farmland'] +
    df['score_rural']      * WEIGHTS['score_rural'] +
    df['score_cleanness']  * WEIGHTS['score_cleanness'] +
    df['score_unavailable']* WEIGHTS['score_unavailable'] +
    df['score_popdensity'] * WEIGHTS['score_popdensity'] +
    df['score_elderratio'] * WEIGHTS['score_elderratio'] +
    df['score_culture']    * WEIGHTS['score_culture'] +
    df['score_income']     * WEIGHTS['score_income']
)

# ------------------------
# 6. 클러스터링 및 등급화(k=5)
# ------------------------
score_cols = list(WEIGHTS.keys())
X = df[score_cols].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

wanted_k = 5
kmeans = KMeans(n_clusters=wanted_k, random_state=42, n_init=10)
df['클러스터'] = kmeans.fit_predict(X_scaled)

# 등급 매핑 (최종점수 평균순)
ranked = df.groupby('클러스터')['최종입지점수'].mean().sort_values(ascending=False)
grade_names = ['최우수', '우수', '보통', '관심', '저적합']
label_map = {clu: rank for clu, rank in zip(ranked.index, grade_names[:len(ranked)])}
df['입지등급'] = df['클러스터'].map(label_map)

# ------------------------
# 7. PCA 시각화
# ------------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
plt.figure(figsize=(10,8))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=df['입지등급'], palette='Set1', s=100)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} 설명)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} 설명)')
plt.title('햇빛연금 입지 클러스터링 결과(PCA, 가중치 총합=1)')
plt.legend()
plt.tight_layout()
plt.show()

# ------------------------
# 8. 결과 요약 출력
# ------------------------
print(df['입지등급'].value_counts())
print(df[['시도','시군구','최종입지점수','입지등급']].sort_values('최종입지점수', ascending=False).head(10))





