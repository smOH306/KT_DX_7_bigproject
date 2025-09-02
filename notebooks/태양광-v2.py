import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager, rc
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import sys

# ==============================================================================
# 1. 설정 (Configuration)
# ==============================================================================
# 파일 경로, 가중치, 클러스터 개수 등 주요 파라미터를 상단에 모아 관리합니다.
FILE_PATH = 'D:/Data/통합_데이터.csv'
WANTED_K = 7  # 엘보우 방법으로 결정한 k값
WEIGHTS = {
    'score_ghi':        0.35,  # 핵심 요인 강화
    'score_unavailable':0.15,  # 2순위 강화
    'score_possible':   0.12,  # 3순위 강화
    'score_farmland':   0.09,  # 효율성 높음
    'score_popdensity': 0.09,  # 효율성 높음
    'score_rural':      0.06,  # 유지
    'score_culture':    0.05,  # 효율성 낮음
    'score_income':     0.04,  # 효율성 매우 낮음
    'score_elevation':  0.03,  # 음의 상관관계
    'score_elderratio': 0.02,  # 효율성 낮음
    'score_cleanness':  0.00,  # 거의 무기여
}
assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-6, "가중치 총합은 반드시 1이어야 합니다."


# ==============================================================================
# 2. 유틸리티 함수 (Utility Functions)
# ==============================================================================
def setup_korean_font():
    """운영체제에 맞는 한글 폰트를 설정합니다."""
    print("한글 폰트를 설정합니다...")
    try:
        if sys.platform == 'darwin':  # macOS
            font_name = 'AppleGothic'
            rc('font', family=font_name)
        elif sys.platform == 'win32':  # Windows
            font_name = 'Malgun Gothic'
            rc('font', family=font_name)
        else:  # Linux
            font_name = 'NanumGothic' # 나눔고딕 설치 필요
            rc('font', family=font_name)
        print(f"'{font_name}' 폰트가 설정되었습니다.")
    except Exception as e:
        print(f"폰트 설정에 실패했습니다. 기본 폰트를 사용합니다. 오류: {e}")
    plt.rcParams['axes.unicode_minus'] = False

def minmax_scaler(series):
    """0과 1 사이로 값을 정규화합니다. 모든 값이 동일할 경우 0.5를 반환합니다."""
    if series.max() == series.min():
        return pd.Series(0.5, index=series.index)
    return (series - series.min()) / (series.max() - series.min())


# ==============================================================================
# 3. 분석 단계별 함수 (Analysis Step Functions)
# ==============================================================================

def load_and_preprocess_data(filepath):
    """데이터를 로드하고 분석에 필요한 파생변수를 생성합니다."""
    print(f"'{filepath}'에서 데이터를 불러옵니다...")
    df = pd.read_csv(filepath)
    
    # 파생변수 생성
    df['설치불가비율'] = (df['주거지역'] + df['상업지역'] + df['공업지역'] + df['교통지역']) / df['총면적']
    df['설치가능면적'] = df['연안습지'] + df['자연초지'] + df['인공초지'] + df['자연나지'] + df['인공나지']
    df['인구밀도'] = df['전체인구'] / df['총면적']
    df['고령비율'] = df['고령인구'] / df['전체인구']
    df['농지면적'] = df['논'] + df['밭']
    
    print("데이터 전처리 및 파생변수 생성이 완료되었습니다.")
    return df

def calculate_scores(df, weights):
    """각 항목별 점수를 계산하고 가중합을 통해 최종 입지 점수를 산출합니다."""
    print("항목별 점수와 최종 입지 점수를 계산합니다...")
    df_scored = df.copy()
    
    # 점수 산정 (높을수록 좋음)
    df_scored['score_ghi']         = minmax_scaler(df_scored['ghi_연간합계'])
    df_scored['score_elevation']   = minmax_scaler(df_scored['고도(중간값)'])
    df_scored['score_possible']    = minmax_scaler(df_scored['설치가능면적'])
    df_scored['score_farmland']    = minmax_scaler(df_scored['농지면적'])
    df_scored['score_rural']       = df_scored['외곽지역']
    df_scored['score_cleanness']   = minmax_scaler(df_scored['종합청렴도'])
    df_scored['score_culture']     = minmax_scaler(df_scored['문화시설_총합'])
    
    # 점수 산정 (낮을수록 좋음 -> 1-minmax)
    df_scored['score_unavailable'] = 1 - minmax_scaler(df_scored['설치불가비율'])
    df_scored['score_popdensity']  = 1 - minmax_scaler(df_scored['인구밀도'])
    df_scored['score_elderratio']  = 1 - minmax_scaler(df_scored['고령비율'])
    df_scored['score_income']      = 1 - minmax_scaler(df_scored['연소득_평균(천원)'])
    
    # 최종 가중합 점수
    df_scored['최종입지점수'] = 0
    for score_col, weight in weights.items():
        df_scored['최종입지점수'] += df_scored[score_col] * weight
        
    return df_scored

def find_optimal_k_elbow(scaled_data, max_k=11):
    """엘보우 방법을 사용하여 최적의 클러스터 개수(k)를 찾고 그래프를 출력합니다."""
    print(f"엘보우 방법으로 최적의 k를 탐색합니다 (최대 k={max_k-1})...")
    inertia_list = []
    k_range = range(1, max_k)
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
        kmeans.fit(scaled_data)
        inertia_list.append(kmeans.inertia_)

    plt.figure(figsize=(10, 6))
    plt.plot(k_range, inertia_list, marker='o', linestyle='--')
    plt.title('엘보우 방법을 이용한 최적의 k 찾기')
    plt.xlabel('클러스터 개수 (k)')
    plt.ylabel('Inertia (군집 내 거리 제곱합)')
    plt.xticks(k_range)
    plt.grid(True)
    plt.show()

def perform_clustering_and_grading(df, score_cols, n_clusters):
    """K-Means 클러스터링을 수행하고, 최종 점수 기반으로 등급을 매깁니다."""
    print(f"{n_clusters}개의 클러스터로 군집화를 수행합니다...")
    X = df[score_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    df['클러스터'] = kmeans.fit_predict(X_scaled)

    # 등급 매핑 (최종점수 평균순)
    grade_names = ['최우수', '우수', '양호', '보통', '관심', '주의', '저적합']
    ranked = df.groupby('클러스터')['최종입지점수'].mean().sort_values(ascending=False)
    label_map = {clu: rank for clu, rank in zip(ranked.index, grade_names[:len(ranked)])}
    df['입지등급'] = df['클러스터'].map(label_map)
    
    print("클러스터링 및 등급화가 완료되었습니다.")
    return df, X_scaled, kmeans, scaler, label_map

def visualize_pca_clusters(df, X_scaled, n_clusters):
    """PCA를 이용해 2D로 차원 축소 후, 클러스터링 결과를 시각화합니다."""
    print("PCA 차원 축소 및 클러스터 시각화를 시작합니다...")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    plt.figure(figsize=(12, 8))
    palette = sns.color_palette("viridis_r", n_clusters)
    
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=df['입지등급'],
                    hue_order=['최우수', '우수', '양호', '보통', '관심', '주의', '저적합'],
                    palette=palette, s=100, alpha=0.8)
                    
    plt.title(f'햇빛연금 입지 클러스터링 결과 (PCA, k={n_clusters})', fontsize=16)
    plt.xlabel(f'주성분 1 ({pca.explained_variance_ratio_[0]:.1%} 설명)', fontsize=12)
    plt.ylabel(f'주성분 2 ({pca.explained_variance_ratio_[1]:.1%} 설명)', fontsize=12)
    plt.legend(title='입지 등급', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.show()

def visualize_cluster_characteristics(kmeans, scaler, score_cols, label_map):
    """레이더 차트를 이용해 각 클러스터의 특성을 시각화합니다."""
    print("레이더 차트로 클러스터별 특성을 시각화합니다...")
    centers_scaled = kmeans.cluster_centers_
    centers_original = scaler.inverse_transform(centers_scaled) # 원래 점수 스케일로 복원
    
    centers_df = pd.DataFrame(centers_original, columns=score_cols)
    centers_df['입지등급'] = centers_df.index.map(label_map)
    centers_df = centers_df.set_index('입지등급').reindex(
        ['최우수', '우수', '양호', '보통', '관심', '주의', '저적합']
    )
    
    labels = centers_df.columns
    num_vars = len(labels)

    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(polar=True))
    palette = sns.color_palette("viridis_r", len(centers_df))
    
    for i, (grade, row) in enumerate(centers_df.iterrows()):
        values = row.values.tolist()
        values += values[:1]
        ax.plot(angles, values, label=grade, color=palette[i], linewidth=2)
        ax.fill(angles, values, color=palette[i], alpha=0.1)

    ax.set_yticklabels([])
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=12)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    plt.title('등급별 입지 특성 레이더 차트', size=20, y=1.1)
    plt.show()


def summarize_results(df):
    """분석 결과를 요약하여 출력합니다."""
    print("\n" + "="*50)
    print("📊 최종 분석 결과 요약")
    print("="*50)

    print("\n[ 등급별 지역 분포 ]")
    grade_order = ['최우수', '우수', '양호', '보통', '관심', '주의', '저적합']
    print(df['입지등급'].value_counts().reindex(grade_order))

    print("\n[ 🏆 상위 15개 지역 ]")
    top_15 = df[['시도','시군구','최종입지점수','입지등급']].sort_values('최종입지점수', ascending=False).head(15)
    top_15.reset_index(drop=True, inplace=True)
    for i, row in top_15.iterrows():
        print(f"{i+1:2d}위 | {row['시도']} {row['시군구']:<10s} | {row['입지등급']:<4s} | 점수: {row['최종입지점수']:.3f}")

    print(f"\n[ 등급별 평균 점수 ]")
    grade_stats = df.groupby('입지등급')['최종입지점수'].agg(['count', 'mean']).round(3)
    grade_stats.columns = ['지역 수', '평균 점수']
    print(grade_stats.reindex(grade_order))
    print("="*50)


# ==============================================================================
# 4. 메인 실행 블록 (Main Execution Block)
# ==============================================================================
if __name__ == "__main__":
    # 0. 환경 설정
    setup_korean_font()
    
    # 1. 데이터 로드 및 전처리
    df_raw = load_and_preprocess_data(FILE_PATH)
    
    # 2. 점수 계산
    df_scored = calculate_scores(df_raw, WEIGHTS)
    
    # 3. 클러스터링 및 등급화
    score_cols = list(WEIGHTS.keys())
    
    # 3-1. (참고) 엘보우 방법으로 k값의 타당성 확인
    X_for_elbow = StandardScaler().fit_transform(df_scored[score_cols].values)
    find_optimal_k_elbow(X_for_elbow)
    
    # 3-2. 최종 클러스터링 및 등급 부여
    df_final, X_scaled, kmeans_model, scaler_obj, label_mapping = perform_clustering_and_grading(
        df_scored, score_cols, WANTED_K
    )
    
    # 4. 시각화
    visualize_pca_clusters(df_final, X_scaled, WANTED_K)
    visualize_cluster_characteristics(kmeans_model, scaler_obj, score_cols, label_mapping)
    
    # 5. 결과 요약 출력
    summarize_results(df_final)


    