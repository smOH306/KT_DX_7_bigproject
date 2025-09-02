import os
os.chdir(r"D:/Data/KT")
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 데이터 로딩
df = pd.read_csv("OBS_ASOS_ANL_.csv", encoding='cp949')

# 지점, 일시 칼럼 삭제
df_drop = df.drop(['지점', '일시','최저기온 나타난날(yyyymmdd)','최고기온 나타난날(yyyymmdd)','일 최다 강수량 나타난날(yyyymmdd)'], axis=1)
df_drop.info()
df_drop.head()


import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
import matplotlib.pyplot as plt
import seaborn as sns

def knn_imputation_basic(df, n_neighbors=5):
    """
    기본 KNN 보간
    
    Parameters:
    - df: 데이터프레임
    - n_neighbors: 사용할 이웃의 수 (기본값: 5)
    
    Returns:
    - df_imputed: 보간된 데이터프레임
    """
    # 수치형 컬럼만 선택
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    # KNN Imputer 생성
    imputer = KNNImputer(n_neighbors=n_neighbors, weights='uniform')
    
    # 보간 실행
    df_imputed = df.copy()
    df_imputed[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    
    return df_imputed

# 사용 예시
df_knn_imputed = knn_imputation_basic(df_drop, n_neighbors=5)
print("KNN 보간 완료!")
df_knn_imputed.info()



# 1. DuckDB로 지점명별 평균값 계산
query = '''
SELECT 지점명,
       AVG("평균기온(°C)") AS 평균기온,
       AVG("최저기온(°C)") AS 최저기온,
       AVG("최고기온(°C)") AS 최고기온,
       AVG("평균최저기온(°C)") AS 평균최저기온,
       AVG("평균최고기온(°C)") AS 평균최고기온,
       AVG("평균 해면기압(hPa)") AS 평균해면기압,
       AVG("합계 강수량(mm)") AS 합계강수량,
       AVG("일 최다 강수량(mm)") AS 일최다강수량,
       AVG("평균 상대습도(%)") AS 평균상대습도,
       AVG("합계 일조시간(hr)") AS 합계일조시간,
       AVG("일조율(%)") AS 일조율,
       AVG("합계 일사량(MJ/m2)") AS 합계일사량,
       AVG("평균 풍속(m/s)") AS 평균풍속,
       AVG("최다 풍향(16방위)") AS 최다풍향,
       AVG("합계 소형 증발량(mm)") AS 합계소형증발량,
       AVG("합계 대형 증발량(mm)") AS 합계대형증발량,
FROM df_knn_imputed
GROUP BY 지점명
ORDER BY 지점명
'''

# DuckDB 실행
df_regional = duckdb.query(query).to_df()

df_regional.head()



# ---------------------------------------------
# df_regional 기반 태양광 발전 지역 클러스터링
# ---------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA


print("🌞 지역별 태양광 발전 적합도 클러스터링 분석")
print("=" * 60)

# 1. 데이터 기본 정보 확인
print(f"📊 분석 대상: {len(df_regional)}개 지역")
print(f"📋 변수 개수: {len(df_regional.columns)}개")
print("\n데이터 미리보기:")
print(df_regional.head())

# 2. 태양광 발전 적합도 지수 생성
df_solar = df_regional.copy()

# 태양광 핵심 지수 계산
df_solar['태양광노출지수'] = (
    df_solar['합계일조시간'] * df_solar['일조율'] / 100 * 
    df_solar['합계일사량'] / 1000
)

# 기온 효율 지수 (15-25도가 최적)
optimal_temp = 20
df_solar['기온효율지수'] = 100 - abs(df_solar['평균기온'] - optimal_temp) * 3

# 대기 청명도 지수
df_solar['대기청명도'] = (
    (100 - df_solar['평균상대습도']) * 0.4 +
    (2000 - df_solar['합계강수량'].clip(0, 2000)) / 20 * 0.4 +
    (df_solar['평균해면기압'] - 1010) * 0.2
)

# 패널 냉각 효과
df_solar['패널냉각효과'] = np.where(
    df_solar['평균풍속'] < 3,
    df_solar['평균풍속'] * 25,
    75 + (df_solar['평균풍속'] - 3) * 5
).clip(0, 100)

# 종합 태양광 적합도 점수
df_solar['태양광적합도점수'] = (
    df_solar['태양광노출지수'] * 0.35 +
    df_solar['기온효율지수'] * 0.25 +
    df_solar['대기청명도'] * 0.25 +
    df_solar['패널냉각효과'] * 0.15
)

print(f"\n✅ 태양광 특화 지수 생성 완료!")
print("생성된 지수:")
print("  - 태양광노출지수: 일조시간 × 일조율 × 일사량")
print("  - 기온효율지수: 20°C 기준 최적 효율")
print("  - 대기청명도: 저습도 + 저강수 + 고기압")
print("  - 패널냉각효과: 적정 풍속 기반")
print("  - 태양광적합도점수: 가중평균 종합점수")

# 3. 클러스터링용 변수 선정
cluster_vars = [
    '합계일조시간', '일조율', '합계일사량',
    '평균기온', '평균상대습도', '합계강수량',
    '평균해면기압', '평균풍속',
    '태양광노출지수', '기온효율지수', '대기청명도', '태양광적합도점수'
]

X = df_solar[cluster_vars]

print(f"\n📋 클러스터링 변수: {len(cluster_vars)}개")
for i, var in enumerate(cluster_vars, 1):
    print(f"  {i:2d}. {var}")

# 4. 데이터 표준화
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"\n✅ StandardScaler 적용 완료")

# 5. 최적 클러스터 수 결정
print(f"\n📊 최적 클러스터 수 탐색...")

range_k = range(2, min(8, len(df_solar)))  # 지역 수에 따라 조정
best_k, best_sil = 0, -1
sil_scores = []
inertias = []

for k in range_k:
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    
    sil_scores.append(sil)
    inertias.append(kmeans.inertia_)
    
    print(f"  k={k}: Silhouette = {sil:.4f}")
    
    if sil > best_sil:
        best_k, best_sil = k, sil

print(f"\n🎯 최적 클러스터 수: {best_k} (Silhouette = {best_sil:.4f})")

# 6. 최종 클러스터링 수행
kmeans_final = KMeans(n_clusters=best_k, n_init=10, random_state=42)
cluster_labels = kmeans_final.fit_predict(X_scaled)
df_solar['cluster'] = cluster_labels

print(f"\n✅ 클러스터링 완료!")

# 클러스터별 지역 수
cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()
print(f"클러스터별 지역 수:")
for cluster, count in cluster_counts.items():
    print(f"  클러스터 {cluster}: {count}개 지역")

# 7. 클러스터별 태양광 적합도 분석
cluster_summary = df_solar.groupby('cluster')[cluster_vars].mean()
solar_ranking = cluster_summary['태양광적합도점수'].sort_values(ascending=False)

# 등급 부여
cluster_to_grade = {cluster: rank+1 for rank, cluster in enumerate(solar_ranking.index)}
df_solar['등급'] = df_solar['cluster'].map(cluster_to_grade)

# 등급 라벨
grade_labels = {
    1: '🥇 최우수 (투자 1순위)',
    2: '🥈 우수 (투자 2순위)',
    3: '🥉 양호 (검토 필요)',
    4: '⭐ 보통 (신중 검토)',
    5: '💧 관심 (조건부)',
    6: '❌ 부적합 (비추천)'
}

df_solar['등급라벨'] = df_solar['등급'].map(lambda x: grade_labels.get(x, f'{x}등급'))

print(f"\n🏆 태양광 발전 적합도 순위:")
for i, (cluster, score) in enumerate(solar_ranking.items()):
    grade = i + 1
    count = cluster_counts[cluster]
    grade_label = grade_labels.get(grade, f'{grade}등급')
    print(f"  {grade_label}: 클러스터 {cluster} (적합도: {score:.1f}, {count}개 지역)")

# 8. 등급별 상세 지역 목록
print(f"\n" + "=" * 60)
print("🏷️  등급별 상세 지역 목록")
print("=" * 60)

for grade in sorted(df_solar['등급'].unique()):
    grade_label = grade_labels.get(grade, f'{grade}등급')
    regions = df_solar[df_solar['등급'] == grade].sort_values('태양광적합도점수', ascending=False)
    
    avg_score = regions['태양광적합도점수'].mean()
    avg_sunshine = regions['합계일조시간'].mean()
    count = len(regions)
    
    print(f"\n{grade_label}")
    print(f"  📊 평균 적합도: {avg_score:.1f}")
    print(f"  ☀️ 평균 일조시간: {avg_sunshine:.0f}시간/년")
    print(f"  📍 해당 지역 수: {count}개")
    print(f"  📋 지역 목록:")
    
    for i, (_, region) in enumerate(regions.iterrows(), 1):
        print(f"    {i:2d}. {region['지점명']:15s} │ "
              f"적합도: {region['태양광적합도점수']:6.1f} │ "
              f"일조: {region['합계일조시간']:4.0f}hr │ "
              f"일사량: {region['합계일사량']:4.0f}MJ")

# 9. TOP 지역 하이라이트
print(f"\n" + "="*60)
print("🎯 태양광 발전 투자 우선순위 TOP 15")
print("="*60)

top_regions = df_solar.sort_values('태양광적합도점수', ascending=False).head(15)
for i, (_, region) in enumerate(top_regions.iterrows(), 1):
    print(f"{i:2d}위. {region['지점명']:15s} │ "
          f"{region['등급라벨']:20s} │ "
          f"적합도: {region['태양광적합도점수']:6.1f} │ "
          f"일조: {region['합계일조시간']:4.0f}hr")

# 10. 시각화
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1) 클러스터 수 결정 그래프
ax1 = axes[0, 0]
ax1_twin = ax1.twinx()

line1 = ax1.plot(range_k, inertias, 'bo-', label='Inertia')
ax1.set_ylabel('Inertia', color='blue')
ax1.tick_params(axis='y', labelcolor='blue')

line2 = ax1_twin.plot(range_k, sil_scores, 'ro-', label='Silhouette')
ax1_twin.axvline(x=best_k, color='green', linestyle='--', alpha=0.7)
ax1_twin.set_ylabel('Silhouette Score', color='red')
ax1_twin.tick_params(axis='y', labelcolor='red')

ax1.set_xlabel('Number of Clusters')
ax1.set_title(f'Optimal k = {best_k}')
ax1.grid(True, alpha=0.3)

# 2) 등급별 지역 수
ax2 = axes[0, 1]
grade_counts = df_solar['등급'].value_counts().sort_index()
colors = ['gold', 'silver', '#CD7F32', 'lightblue', 'lightcoral', 'lightgray'][:len(grade_counts)]
ax2.bar(grade_counts.index, grade_counts.values, color=colors, alpha=0.8)
ax2.set_xlabel('등급 (1=최우수)')
ax2.set_ylabel('지역 수')
ax2.set_title('등급별 지역 수')
ax2.grid(True, alpha=0.3)

# 3) 적합도 분포
ax3 = axes[0, 2]
ax3.hist(df_solar['태양광적합도점수'], bins=12, alpha=0.7, color='orange', edgecolor='black')
ax3.axvline(df_solar['태양광적합도점수'].mean(), color='red', linestyle='--', 
           label=f'평균: {df_solar["태양광적합도점수"].mean():.1f}')
ax3.set_xlabel('태양광 적합도 점수')
ax3.set_ylabel('지역 수')
ax3.set_title('태양광 적합도 분포')
ax3.legend()
ax3.grid(True, alpha=0.3)

# 4) PCA 시각화
ax4 = axes[1, 0]
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

colors_pca = ['red', 'blue', 'green', 'orange', 'purple', 'brown'][:best_k]
for i in range(best_k):
    mask = cluster_labels == i
    rank = list(solar_ranking.index).index(i) + 1
    ax4.scatter(X_pca[mask, 0], X_pca[mask, 1], 
               c=colors_pca[i], label=f'등급 {rank}', alpha=0.7, s=80)

ax4.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
ax4.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
ax4.set_title('PCA 기반 태양광 클러스터')
ax4.legend()
ax4.grid(True, alpha=0.3)

# 5) 일조시간 vs 적합도
ax5 = axes[1, 1]
for i, grade in enumerate(sorted(df_solar['등급'].unique())):
    grade_data = df_solar[df_solar['등급'] == grade]
    ax5.scatter(grade_data['합계일조시간'], grade_data['태양광적합도점수'],
               c=colors[i], label=f'{grade}등급', alpha=0.7, s=80)

ax5.set_xlabel('연간 일조시간 (hr)')
ax5.set_ylabel('태양광 적합도 점수')
ax5.set_title('일조시간 vs 태양광 적합도')
ax5.legend()
ax5.grid(True, alpha=0.3)

# 6) 등급별 상세 특성 히트맵
ax6 = axes[1, 2]
heatmap_vars = ['합계일조시간', '일조율', '합계일사량', '평균기온', '태양광적합도점수']
heatmap_data = cluster_summary[heatmap_vars].loc[solar_ranking.index]

# 정규화 (0-100 스케일)
for col in heatmap_vars:
    min_val = heatmap_data[col].min()
    max_val = heatmap_data[col].max()
    heatmap_data[col] = ((heatmap_data[col] - min_val) / (max_val - min_val)) * 100

im = ax6.imshow(heatmap_data.values, cmap='YlOrRd', aspect='auto')
ax6.set_xticks(range(len(heatmap_vars)))
ax6.set_xticklabels([var.replace('합계', '').replace('평균', '') for var in heatmap_vars], 
                   rotation=45, ha='right')
ax6.set_yticks(range(best_k))
ax6.set_yticklabels([f'등급 {list(solar_ranking.index).index(i)+1}' for i in solar_ranking.index])
ax6.set_title('등급별 특성 비교')

# 히트맵 값 표시
for i in range(best_k):
    for j in range(len(heatmap_vars)):
        text = ax6.text(j, i, f'{heatmap_data.iloc[i, j]:.0f}', 
                       ha="center", va="center", color="black", fontsize=8)

plt.colorbar(im, ax=ax6, shrink=0.6)
plt.tight_layout()
plt.show()

# 11. 결과 저장 및 함수 제공
result_df = df_solar[['지점명', '등급', '등급라벨', '태양광적합도점수', 
                     '합계일조시간', '일조율', '합계일사량', '평균기온']].copy()
result_df = result_df.sort_values(['등급', '태양광적합도점수'], ascending=[True, False])

result_df.to_csv('지역별_태양광_적합도_분석결과.csv', index=False, encoding='utf-8-sig')

# 편의 함수
def 지역조회(지점명):
    """특정 지역의 태양광 적합도 정보 조회"""
    result = df_solar[df_solar['지점명'] == 지점명]
    if len(result) == 0:
        print(f"❌ '{지점명}' 지역을 찾을 수 없습니다.")
        return None
    
    info = result.iloc[0]
    print(f"\n🔍 {지점명} 태양광 적합도 정보")
    print("="*40)
    print(f"🏅 등급: {info['등급라벨']}")
    print(f"📊 적합도점수: {info['태양광적합도점수']:.1f}")
    print(f"☀️ 일조시간: {info['합계일조시간']:.0f}시간/년")
    print(f"📈 일조율: {info['일조율']:.1f}%")
    print(f"🌞 일사량: {info['합계일사량']:.0f}MJ/m²")
    print(f"🌡️ 평균기온: {info['평균기온']:.1f}°C")
    
    rank = (df_solar['태양광적합도점수'] > info['태양광적합도점수']).sum() + 1
    print(f"🏆 전체 순위: {rank}위/{len(df_solar)}개 지역")
    
    return info

def 등급별지역(등급):
    """특정 등급의 모든 지역 조회"""
    regions = df_solar[df_solar['등급'] == 등급]['지점명'].tolist()
    grade_label = grade_labels.get(등급, f'{등급}등급')
    print(f"{grade_label} 지역 목록 ({len(regions)}개):")
    for region in regions:
        print(f"  - {region}")
    return regions

# 12. 최종 요약
print(f"\n" + "="*60)
print("🎉 지역별 태양광 발전 클러스터링 분석 완료!")
print("="*60)

print(f"\n📊 분석 결과 요약:")
print(f"  • 총 분석 지역: {len(df_solar)}개")
print(f"  • 클러스터 개수: {best_k}개")
print(f"  • Silhouette Score: {best_sil:.4f}")

print(f"\n🏆 등급별 지역 수:")
for grade in sorted(df_solar['등급'].unique()):
    count = len(df_solar[df_solar['등급'] == grade])
    percentage = count / len(df_solar) * 100
    grade_label = grade_labels.get(grade, f'{grade}등급')
    print(f"  {grade_label}: {count}개 ({percentage:.1f}%)")

print(f"\n💡 주요 발견:")
best_region = df_solar.loc[df_solar['태양광적합도점수'].idxmax()]
print(f"  • 최우수 지역: {best_region['지점명']} (적합도: {best_region['태양광적합도점수']:.1f})")
print(f"  • 평균 적합도: {df_solar['태양광적합도점수'].mean():.1f}")
print(f"  • 1등급 지역: {len(df_solar[df_solar['등급']==1])}개 (우선 투자 대상)")

print(f"\n🔧 활용 방법:")
print(f"  지역조회('서울')  - 특정 지역 정보")
print(f"  등급별지역(1)     - 1등급 지역 목록")
print(f"  📁 결과 파일: '지역별_태양광_적합도_분석결과.csv'")

print(f"\n✅ df_solar 변수에 클러스터링 결과 저장됨!")
