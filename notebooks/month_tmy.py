import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import duckdb
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# 한글 폰트 설정 (Windows 환경)
plt.rcParams['font.family'] = 'Malgun Gothic'  
plt.rcParams['axes.unicode_minus'] = False  # 마이너스 기호 깨짐 방지

print("🌞 한국 89개 시군구 태양광 적합도 클러스터링 분석 (가중치 적용)")
print("="*70)

# 1단계: 데이터 로드 및 전처리
path = 'D:/Data/Kt/'
df = pd.read_csv(path + '한국_89개_시군구_TMY_월별평균.csv')

print(f"✅ 데이터 로드 완료: {df.shape}")

# 컬럼명 한글로 변경
df = df.rename(columns={
    '지역명': '지역명',
    '월': '월',
    'ghi_monthly_avg': '전천일사량_월평균(W/m²)',
    'dni_monthly_avg': '직달일사량_월평균(W/m²)',
    'dhi_monthly_avg': '산란일사량_월평균(W/m²)',
    'temp_air_monthly_avg': '기온_월평균(℃)',
    'wind_speed_monthly_avg': '풍속_월평균(m/s)',
    'pressure_monthly_avg': '대기압_월평균(Pa)',
    'relative_humidity_monthly_avg': '상대습도_월평균(%)'
})

# 대기압을 hPa(헥토파스칼)로 변환
df['대기압_월평균(hPa)'] = df['대기압_월평균(Pa)'] / 100
df = df.drop(columns=['대기압_월평균(Pa)'])

print("✅ 컬럼명 변경 및 단위 변환 완료")

# 2단계: DuckDB로 월별 → 연별 집계
query = '''
SELECT 지역명,
       SUM("전천일사량_월평균(W/m²)") AS 전천일사량,
       SUM("직달일사량_월평균(W/m²)") AS 직달일사량,
       SUM("산란일사량_월평균(W/m²)") AS 산란일사량,
       AVG("기온_월평균(℃)") AS 연평균기온,
       AVG("풍속_월평균(m/s)") AS 연평균풍속,
       AVG("대기압_월평균(hPa)") AS 연평균대기압,
       AVG("상대습도_월평균(%)") AS 연평균상대습도
FROM df
GROUP BY 지역명
ORDER BY 지역명
'''

df_yearly = duckdb.query(query).to_df()
print(f"✅ 연별 집계 완료: {df_yearly.shape}")

# 3단계: 태양광 특화 지수 생성 (가중치 적용)
print("\n🔧 태양광 특화 지수 생성 중...")

# 기온 효율 지수 (20°C 기준 최적, 벗어날수록 감소)
optimal_temp = 20
df_yearly['기온효율지수'] = 100 - abs(df_yearly['연평균기온'] - optimal_temp) * 2

# 풍속 효과 지수 (2-4m/s 최적)
def wind_efficiency(wind_speed):
    if 2 <= wind_speed <= 4:
        return 100
    elif wind_speed < 2:
        return wind_speed * 50  # 2m/s까지 선형 증가
    else:
        return max(100 - (wind_speed - 4) * 10, 0)  # 4m/s 초과시 감소

df_yearly['풍속효과지수'] = df_yearly['연평균풍속'].apply(wind_efficiency)

# 습도 역효과 지수 (습도 낮을수록 좋음)
df_yearly['습도역효과지수'] = 100 - df_yearly['연평균상대습도']

# 대기압 효과 (1013hPa 기준, 높을수록 맑은 날씨)
df_yearly['대기압효과지수'] = (df_yearly['연평균대기압'] - 1000) * 2

# 종합 태양광 적합도 지수 (가중치 적용)
df_yearly['태양광적합도지수'] = (
    (df_yearly['전천일사량'] / 10) * 0.40 +           # 전천일사량 40%
    df_yearly['기온효율지수'] * 0.25 +                # 기온효율 25%
    df_yearly['습도역효과지수'] * 0.15 +              # 습도역효과 15%
    df_yearly['풍속효과지수'] * 0.10 +                # 풍속효과 10%
    (df_yearly['직달일사량'] / 20) * 0.05 +           # 직달일사량 5%
    df_yearly['대기압효과지수'] * 0.05                # 대기압효과 5%
)

print("✅ 태양광 특화 지수 생성 완료")
print("  - 전천일사량 (40%), 기온효율 (25%), 습도역효과 (15%)")
print("  - 풍속효과 (10%), 직달일사량 (5%), 대기압효과 (5%)")

# 4단계: 가중치 적용 클러스터링 준비
features_weighted = [
    '전천일사량', '기온효율지수', '습도역효과지수', 
    '풍속효과지수', '직달일사량', '대기압효과지수'
]

# 가중치 배열 (중요도 순서)
feature_weights = [0.40, 0.25, 0.15, 0.10, 0.05, 0.05]

# 표준화
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_yearly[features_weighted])

# 가중치 적용
X_weighted = X_scaled * np.array(feature_weights)

print("✅ 가중치 적용 표준화 완료")

# 5단계: 최적 클러스터 수 탐색
print("\n📊 최적 클러스터 수 탐색 중...")
best_k = 0
best_score = -1
silhouette_scores = []

for k in range(2, 10):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_weighted)
    score = silhouette_score(X_weighted, labels)
    silhouette_scores.append(score)
    print(f"  k={k}: 실루엣 점수 = {score:.4f}")
    if score > best_score:
        best_k, best_score = k, score
        
print(f"\n🎯 최적 클러스터 수: {best_k} (점수: {best_score:.4f})")

# 6단계: 최종 클러스터링 실행
kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
cluster_labels = kmeans_final.fit_predict(X_weighted)
df_yearly['클러스터'] = cluster_labels

print("✅ 가중치 기반 클러스터링 완료!")
cluster_counts = df_yearly['클러스터'].value_counts().sort_index()
for cluster, count in cluster_counts.items():
    print(f"  클러스터 {cluster}: {count}개 지역")

# 7단계: 클러스터별 특성 분석
original_features = ['전천일사량', '직달일사량', '산란일사량', 
                    '연평균기온', '연평균풍속', '연평균대기압', '연평균상대습도']

cluster_summary = df_yearly.groupby('클러스터')[original_features + ['태양광적합도지수']].mean().round(1)
print("\n📊 클러스터별 특성 요약:")
print(cluster_summary)

# 8단계: 적합도 라벨링 (태양광적합도지수 기준)
cluster_summary_solar = df_yearly.groupby('클러스터')['태양광적합도지수'].mean()
better_cluster = cluster_summary_solar.idxmax()

# 다중 클러스터일 경우 등급 부여
cluster_ranks = cluster_summary_solar.sort_values(ascending=False)
if best_k == 2:
    cluster_mapping = {better_cluster: '적합', 1 - better_cluster: '부적합'}
elif best_k == 3:
    clusters_sorted = cluster_ranks.index.tolist()
    cluster_mapping = {clusters_sorted[0]: '최적합', clusters_sorted[1]: '적합', clusters_sorted[2]: '부적합'}
else:
    clusters_sorted = cluster_ranks.index.tolist()
    cluster_mapping = {}
    grades = ['최우수', '우수', '양호', '보통', '관심', '부적합']
    for i, cluster in enumerate(clusters_sorted):
        cluster_mapping[cluster] = grades[min(i, len(grades)-1)]

df_yearly['적합도'] = df_yearly['클러스터'].map(cluster_mapping)

print("\n✅ 적합도 라벨 추가 완료!")
print("적합도별 지역 수:")
suitability_counts = df_yearly['적합도'].value_counts()
for suitability, count in suitability_counts.items():
    print(f"  {suitability}: {count}개 지역")

# 9단계: 적합도별 상세 분석
print("\n📊 적합도별 특성 요약:")
suitability_summary = df_yearly.groupby('적합도')[original_features + ['태양광적합도지수']].mean().round(1)
print(suitability_summary)

print("\n🏷️ 적합도별 지역 목록:")
for suitability in df_yearly['적합도'].unique():
    regions = df_yearly[df_yearly['적합도'] == suitability]['지역명'].tolist()
    print(f"\n{suitability} 지역 ({len(regions)}개):")
    
    # 10개씩 줄바꿈해서 출력
    for i in range(0, len(regions), 10):
        print(f"  {', '.join(regions[i:i+10])}")

# 10단계: PCA 시각화
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_weighted)

plt.figure(figsize=(14, 8))

# 적합도별 색상 설정
unique_suitabilities = df_yearly['적합도'].unique()
colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(unique_suitabilities)))

for i, suitability in enumerate(unique_suitabilities):
    mask = df_yearly['적합도'] == suitability
    count = len(df_yearly[mask])
    plt.scatter(X_pca[mask, 0], X_pca[mask, 1], 
               c=[colors[i]], label=f'{suitability} ({count}개)', 
               alpha=0.7, s=80, edgecolors='black', linewidth=0.5)

plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} 설명)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} 설명)')
plt.title('가중치 기반 태양광 발전 적합도 분석 결과')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print(f"PCA 총 설명력: {sum(pca.explained_variance_ratio_):.1%}")

# 11단계: 상위 지역 분석
print("\n🏆 태양광 적합도 상위 20개 지역:")
top_regions = df_yearly.nlargest(20, '태양광적합도지수')[['지역명', '적합도', '태양광적합도지수', '전천일사량', '연평균기온']]
for i, (_, row) in enumerate(top_regions.iterrows(), 1):
    print(f"{i:2d}위. {row['지역명']:12s} │ {row['적합도']:6s} │ "
          f"지수: {row['태양광적합도지수']:5.1f} │ 일사량: {row['전천일사량']:4.0f} │ 기온: {row['연평균기온']:4.1f}°C")

# 12단계: 적합도별 상세 해석
print("\n🔍 적합도별 특성 해석:")

for suitability in df_yearly['적합도'].unique():
    char = suitability_summary.loc[suitability]
    regions = df_yearly[df_yearly['적합도'] == suitability]['지역명'].tolist()
    
    print(f"\n{suitability} 지역:")
    print(f"  태양광적합도지수: {char['태양광적합도지수']:.1f}")
    print(f"  전천일사량: {char['전천일사량']:.0f}")
    print(f"  연평균기온: {char['연평균기온']:.1f}°C")
    print(f"  연평균풍속: {char['연평균풍속']:.1f}m/s")
    print(f"  연평균상대습도: {char['연평균상대습도']:.1f}%")
    print(f"  대표 지역: {', '.join(regions[:5])}...")

# 13단계: 결과 저장
result_df_final = df_yearly[['지역명', '적합도', '클러스터', '태양광적합도지수'] + original_features].copy()
result_df_final = result_df_final.sort_values(['태양광적합도지수'], ascending=[False])

save_path_final = 'D:/Data/Kt/지역별_태양광적합도_가중치분석결과.csv'
result_df_final.to_csv(save_path_final, index=False, encoding='utf-8-sig')

print(f"\n📁 최종 결과 저장: {save_path_final}")
print(f"저장된 데이터: {len(result_df_final)}개 지역")

# 14단계: 최종 요약
print(f"\n" + "="*70)
print("🎉 가중치 기반 태양광 적합도 클러스터링 분석 완료!")
print("="*70)

print(f"\n🎯 최종 분석 결과:")
for suitability in df_yearly['적합도'].unique():
    count = len(df_yearly[df_yearly['적합도'] == suitability])
    percentage = count / len(df_yearly) * 100
    avg_index = df_yearly[df_yearly['적합도'] == suitability]['태양광적합도지수'].mean()
    avg_solar = df_yearly[df_yearly['적합도'] == suitability]['전천일사량'].mean()
    print(f"  {suitability} 지역: {count}개 ({percentage:.1f}%)")
    print(f"    평균 적합도지수: {avg_index:.1f}")
    print(f"    평균 일사량: {avg_solar:.0f}")

print(f"\n💡 투자 권장사항:")
optimal_regions = df_yearly[df_yearly['적합도'].isin(['최적합', '적합', '최우수', '우수'])]['지역명'].tolist()
print(f"  • 우선 투자 대상: {len(optimal_regions)}개 지역")
print(f"  • 가중치 적용으로 더 정확한 적합도 평가")
print(f"  • 전천일사량(40%) + 기온효율(25%) 중심 분석")

print(f"\n📄 저장된 파일:")
print(f"  • {save_path_final}")
print(f"  • 태양광적합도지수, 적합도 등급, 전체 기상 변수 포함")

print(f"\n✅ 모든 분석 완료!")
