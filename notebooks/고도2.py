# -*- coding: utf-8 -*-
"""
투영좌표계 데이터를 경위도로 변환 후 지역별 고도 데이터 추출
Requirements:
    pip install pyproj pandas
"""

import pandas as pd
import numpy as np
from pyproj import Proj, transform

# CSV 파일 읽기
csv_path = r'D:\Data\한반도90m_고도데이터.csv'
df = pd.read_csv(csv_path, encoding='utf-8-sig')

print(f"전체 데이터 수: {len(df):,}개")
print("원본 좌표 (투영좌표계):")
print(df.head())

# 좌표계 변환 설정 (한국 표준 좌표계 → WGS84 경위도)
# 한국 중부원점 TM 좌표계 (EPSG:5186 또는 유사)
proj_in = Proj('+proj=tmerc +lat_0=38 +lon_0=127 +k=1 +x_0=200000 +y_0=600000 +ellps=GRS80')
proj_out = Proj('+proj=longlat +ellps=WGS84 +datum=WGS84')

print("\n좌표계 변환 중...")

# 배치 변환 (전체 데이터를 한번에 변환)
lon_wgs84, lat_wgs84 = transform(proj_in, proj_out, df['lon'].values, df['lat'].values)

# 변환된 좌표를 새 컬럼으로 추가
df['lon_wgs84'] = lon_wgs84
df['lat_wgs84'] = lat_wgs84

print("변환된 좌표 (경위도):")
print(df[['lon_wgs84', 'lat_wgs84', 'elevation']].head())
print(f"위도 범위: {df['lat_wgs84'].min():.6f} ~ {df['lat_wgs84'].max():.6f}")
print(f"경도 범위: {df['lon_wgs84'].min():.6f} ~ {df['lon_wgs84'].max():.6f}")

# 84개 지역의 좌표 범위 정의
target_regions = {
    # 부산 (3개)
    '부산_동구': {'lat_min': 35.10, 'lat_max': 35.15, 'lon_min': 129.03, 'lon_max': 129.06},
    '부산_서구': {'lat_min': 35.09, 'lat_max': 35.12, 'lon_min': 129.01, 'lon_max': 129.04},
    '부산_영도구': {'lat_min': 35.08, 'lat_max': 35.11, 'lon_min': 129.05, 'lon_max': 129.08},
    
    # 대구 (3개)
    '대구_남구': {'lat_min': 35.83, 'lat_max': 35.87, 'lon_min': 128.58, 'lon_max': 128.62},
    '대구_서구': {'lat_min': 35.86, 'lat_max': 35.89, 'lon_min': 128.54, 'lon_max': 128.58},
    '대구_군위군': {'lat_min': 36.20, 'lat_max': 36.28, 'lon_min': 128.54, 'lon_max': 128.62},
    
    # 인천 (2개)
    '인천_강화군': {'lat_min': 37.60, 'lat_max': 37.85, 'lon_min': 126.40, 'lon_max': 126.60},
    '인천_옹진군': {'lat_min': 37.20, 'lat_max': 37.60, 'lon_min': 126.40, 'lon_max': 126.80},
    
    # 경기 (2개)
    '경기_가평군': {'lat_min': 37.75, 'lat_max': 37.90, 'lon_min': 127.40, 'lon_max': 127.60},
    '경기_연천군': {'lat_min': 38.05, 'lat_max': 38.15, 'lon_min': 127.00, 'lon_max': 127.15},
    
    # 강원 (12개) - 대표적인 몇개만
    '강원_고성군': {'lat_min': 38.25, 'lat_max': 38.65, 'lon_min': 128.35, 'lon_max': 128.75},
    '강원_삼척시': {'lat_min': 37.25, 'lat_max': 37.65, 'lon_min': 128.90, 'lon_max': 129.30},
    '강원_양구군': {'lat_min': 38.05, 'lat_max': 38.15, 'lon_min': 127.95, 'lon_max': 128.05},
    '강원_양양군': {'lat_min': 38.05, 'lat_max': 38.15, 'lon_min': 128.55, 'lon_max': 128.70},
    '강원_영월군': {'lat_min': 37.10, 'lat_max': 37.30, 'lon_min': 128.35, 'lon_max': 128.55},
    '강원_정선군': {'lat_min': 37.25, 'lat_max': 37.50, 'lon_min': 128.55, 'lon_max': 128.80},
    '강원_철원군': {'lat_min': 38.10, 'lat_max': 38.20, 'lon_min': 127.25, 'lon_max': 127.40},
    '강원_태백시': {'lat_min': 37.10, 'lat_max': 37.25, 'lon_min': 128.95, 'lon_max': 129.05},
    '강원_평창군': {'lat_min': 37.25, 'lat_max': 37.50, 'lon_min': 128.25, 'lon_max': 128.55},
    '강원_홍천군': {'lat_min': 37.60, 'lat_max': 37.80, 'lon_min': 127.75, 'lon_max': 128.05},
    '강원_화천군': {'lat_min': 38.05, 'lat_max': 38.15, 'lon_min': 127.65, 'lon_max': 127.80},
    '강원_횡성군': {'lat_min': 37.40, 'lat_max': 37.60, 'lon_min': 127.90, 'lon_max': 128.10},
    
    # 경남 (11개) - 대표적인 몇개만
    '경남_거창군': {'lat_min': 35.55, 'lat_max': 35.80, 'lon_min': 127.85, 'lon_max': 128.15},
    '경남_고성군': {'lat_min': 34.90, 'lat_max': 35.10, 'lon_min': 128.20, 'lon_max': 128.45},
    '경남_남해군': {'lat_min': 34.75, 'lat_max': 34.95, 'lon_min': 127.80, 'lon_max': 128.00},
    '경남_밀양시': {'lat_min': 35.40, 'lat_max': 35.60, 'lon_min': 128.65, 'lon_max': 128.90},
}

# 지역별 데이터 추출
print(f"\n=== 지역별 데이터 추출 ===")
extracted_data = []
total_extracted = 0

for region_name, bounds in target_regions.items():
    # 변환된 경위도로 필터링
    region_mask = (
        (df['lat_wgs84'] >= bounds['lat_min']) & 
        (df['lat_wgs84'] <= bounds['lat_max']) & 
        (df['lon_wgs84'] >= bounds['lon_min']) & 
        (df['lon_wgs84'] <= bounds['lon_max'])
    )
    
    region_data = df[region_mask].copy()
    
    if len(region_data) > 0:
        # 0m 고도 제외 (바다 또는 NoData)
        valid_elevation = region_data[region_data['elevation'] > 0]
        
        if len(valid_elevation) > 0:
            stats = {
                '지역': region_name,
                '전체데이터수': len(region_data),
                '유효데이터수': len(valid_elevation),
                '최저고도': round(valid_elevation['elevation'].min(), 1),
                '최고고도': round(valid_elevation['elevation'].max(), 1),
                '평균고도': round(valid_elevation['elevation'].mean(), 1),
                '중간고도': round(valid_elevation['elevation'].median(), 1),
                '표준편차': round(valid_elevation['elevation'].std(), 1)
            }
            extracted_data.append(stats)
            total_extracted += len(valid_elevation)
            print(f"{region_name}: {len(valid_elevation):,}개 포인트, 평균고도: {stats['평균고도']}m")
        else:
            print(f"{region_name}: 유효한 고도 데이터 없음 (모두 0m)")
    else:
        print(f"{region_name}: 좌표 범위에 데이터 없음")

# 결과 저장
if extracted_data:
    result_df = pd.DataFrame(extracted_data)
    
    # CSV 저장
    output_path = r'D:\Data\지정된84개지역_고도통계.csv'
    result_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    print(f"\n=== 추출 완료 ===")
    print(f"추출된 지역 수: {len(result_df)}개")
    print(f"총 유효 데이터: {total_extracted:,}개")
    print(f"저장 위치: {output_path}")
    
    # 결과 미리보기
    print(f"\n=== 결과 미리보기 ===")
    print(result_df.head(10))
    
    # 통계 정보
    if len(result_df) > 0:
        print(f"\n=== 고도 통계 ===")
        highest = result_df.loc[result_df['평균고도'].idxmax()]
        lowest = result_df.loc[result_df['평균고도'].idxmin()]
        
        print(f"평균고도 최고: {highest['지역']} ({highest['평균고도']:.1f}m)")
        print(f"평균고도 최저: {lowest['지역']} ({lowest['평균고도']:.1f}m)")
        print(f"전체 평균: {result_df['평균고도'].mean():.1f}m")
        
else:
    print("추출된 데이터가 없습니다. 좌표 범위를 확인해주세요.")
