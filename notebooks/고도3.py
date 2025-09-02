import pandas as pd
import numpy as np
import duckdb
# 파일 첫 몇 줄 확인
with open(r'D:\Data\OUTPUT.csv', 'r') as f:
    for i, line in enumerate(f):
        print(f"Line {i}: '{line.strip()}'")
        if i >= 5:
            break
import pandas as pd

df = pd.read_csv(r'D:\Data\OUTPUT.csv', 
                 sep='\s+',                    # 공백(스페이스/탭) 구분
                 header=None, 
                 names=['x', 'y', 'elevation'],
                 engine='python')


from pyproj import Transformer

# 데이터 타입 확인 및 변환
print("데이터 타입:", df.dtypes)
print("첫 5행:")
print(df.head())

# 숫자형으로 변환 (필요한 경우)
df['x'] = pd.to_numeric(df['x'], errors='coerce')
df['y'] = pd.to_numeric(df['y'], errors='coerce') 
df['elevation'] = pd.to_numeric(df['elevation'], errors='coerce')

# 좌표계 변환 (EPSG:5186 → EPSG:4326)
tf = Transformer.from_crs(5186, 4326, always_xy=True)
df['lon'], df['lat'] = tf.transform(df['x'].values, df['y'].values)

print("변환된 데이터:")
print(df[['lon', 'lat', 'elevation']].head())

# 4. 84개 지역의 좌표 범위 정의
target_regions = {
    # 부산 (3개)
    '부산_동구': {'lat_min': 35.115, 'lat_max': 35.145, 'lon_min': 129.030, 'lon_max': 129.065},
    '부산_서구': {'lat_min': 35.090, 'lat_max': 35.120, 'lon_min': 129.010, 'lon_max': 129.040},
    '부산_영도구': {'lat_min': 35.085, 'lat_max': 35.115, 'lon_min': 129.050, 'lon_max': 129.085},
    
    # 대구 (3개)
    '대구_남구': {'lat_min': 35.830, 'lat_max': 35.870, 'lon_min': 128.580, 'lon_max': 128.620},
    '대구_서구': {'lat_min': 35.860, 'lat_max': 35.890, 'lon_min': 128.540, 'lon_max': 128.580},
    '대구_군위군': {'lat_min': 36.200, 'lat_max': 36.280, 'lon_min': 128.540, 'lon_max': 128.620},
    
    # 인천 (2개)
    '인천_강화군': {'lat_min': 37.600, 'lat_max': 37.850, 'lon_min': 126.400, 'lon_max': 126.600},
    '인천_옹진군': {'lat_min': 37.200, 'lat_max': 37.600, 'lon_min': 126.400, 'lon_max': 126.800},
    
    # 경기 (2개)
    '경기_가평군': {'lat_min': 37.750, 'lat_max': 37.900, 'lon_min': 127.400, 'lon_max': 127.600},
    '경기_연천군': {'lat_min': 38.050, 'lat_max': 38.150, 'lon_min': 127.000, 'lon_max': 127.150},
    
    # 강원 (12개)
    '강원_고성군': {'lat_min': 38.250, 'lat_max': 38.650, 'lon_min': 128.350, 'lon_max': 128.750},
    '강원_삼척시': {'lat_min': 37.250, 'lat_max': 37.650, 'lon_min': 128.900, 'lon_max': 129.300},
    '강원_양구군': {'lat_min': 38.050, 'lat_max': 38.150, 'lon_min': 127.950, 'lon_max': 128.050},
    '강원_양양군': {'lat_min': 38.050, 'lat_max': 38.150, 'lon_min': 128.550, 'lon_max': 128.700},
    '강원_영월군': {'lat_min': 37.100, 'lat_max': 37.300, 'lon_min': 128.350, 'lon_max': 128.550},
    '강원_정선군': {'lat_min': 37.250, 'lat_max': 37.500, 'lon_min': 128.550, 'lon_max': 128.800},
    '강원_철원군': {'lat_min': 38.100, 'lat_max': 38.200, 'lon_min': 127.250, 'lon_max': 127.400},
    '강원_태백시': {'lat_min': 37.100, 'lat_max': 37.250, 'lon_min': 128.950, 'lon_max': 129.050},
    '강원_평창군': {'lat_min': 37.250, 'lat_max': 37.500, 'lon_min': 128.250, 'lon_max': 128.550},
    '강원_홍천군': {'lat_min': 37.600, 'lat_max': 37.800, 'lon_min': 127.750, 'lon_max': 128.050},
    '강원_화천군': {'lat_min': 38.050, 'lat_max': 38.150, 'lon_min': 127.650, 'lon_max': 127.800},
    '강원_횡성군': {'lat_min': 37.400, 'lat_max': 37.600, 'lon_min': 127.900, 'lon_max': 128.100},
    
    # 충북 (6개)
    '충북_괴산군': {'lat_min': 36.750, 'lat_max': 36.900, 'lon_min': 127.750, 'lon_max': 127.900},
    '충북_단양군': {'lat_min': 36.950, 'lat_max': 37.050, 'lon_min': 128.300, 'lon_max': 128.450},
    '충북_보은군': {'lat_min': 36.450, 'lat_max': 36.550, 'lon_min': 127.700, 'lon_max': 127.800},
    '충북_영동군': {'lat_min': 36.150, 'lat_max': 36.250, 'lon_min': 127.750, 'lon_max': 127.850},
    '충북_옥천군': {'lat_min': 36.250, 'lat_max': 36.350, 'lon_min': 127.550, 'lon_max': 127.650},
    '충북_제천시': {'lat_min': 37.100, 'lat_max': 37.200, 'lon_min': 128.150, 'lon_max': 128.250},
    
    # 충남 (9개)
    '충남_공주시': {'lat_min': 36.400, 'lat_max': 36.500, 'lon_min': 127.100, 'lon_max': 127.200},
    '충남_금산군': {'lat_min': 36.050, 'lat_max': 36.150, 'lon_min': 127.450, 'lon_max': 127.550},
    '충남_논산시': {'lat_min': 36.150, 'lat_max': 36.250, 'lon_min': 127.050, 'lon_max': 127.150},
    '충남_보령시': {'lat_min': 36.300, 'lat_max': 36.400, 'lon_min': 126.550, 'lon_max': 126.700},
    '충남_부여군': {'lat_min': 36.250, 'lat_max': 36.350, 'lon_min': 126.850, 'lon_max': 126.950},
    '충남_서천군': {'lat_min': 36.050, 'lat_max': 36.150, 'lon_min': 126.650, 'lon_max': 126.750},
    '충남_예산군': {'lat_min': 36.650, 'lat_max': 36.750, 'lon_min': 126.800, 'lon_max': 126.900},
    '충남_청양군': {'lat_min': 36.420, 'lat_max': 36.520, 'lon_min': 126.750, 'lon_max': 126.850},
    '충남_태안군': {'lat_min': 36.700, 'lat_max': 36.800, 'lon_min': 126.250, 'lon_max': 126.350},
    
    # 전북 (10개)
    '전북_고창군': {'lat_min': 35.400, 'lat_max': 35.500, 'lon_min': 126.650, 'lon_max': 126.750},
    '전북_김제시': {'lat_min': 35.750, 'lat_max': 35.850, 'lon_min': 126.850, 'lon_max': 126.950},
    '전북_남원시': {'lat_min': 35.350, 'lat_max': 35.500, 'lon_min': 127.350, 'lon_max': 127.450},
    '전북_무주군': {'lat_min': 35.950, 'lat_max': 36.050, 'lon_min': 127.600, 'lon_max': 127.750},
    '전북_부안군': {'lat_min': 35.700, 'lat_max': 35.800, 'lon_min': 126.700, 'lon_max': 126.800},
    '전북_순창군': {'lat_min': 35.350, 'lat_max': 35.450, 'lon_min': 127.100, 'lon_max': 127.200},
    '전북_임실군': {'lat_min': 35.550, 'lat_max': 35.700, 'lon_min': 127.250, 'lon_max': 127.350},
    '전북_장수군': {'lat_min': 35.600, 'lat_max': 35.700, 'lon_min': 127.500, 'lon_max': 127.600},
    '전북_정읍시': {'lat_min': 35.550, 'lat_max': 35.650, 'lon_min': 126.800, 'lon_max': 126.950},
    '전북_진안군': {'lat_min': 35.750, 'lat_max': 35.850, 'lon_min': 127.400, 'lon_max': 127.500},
    
    # 전남 (16개)
    '전남_강진군': {'lat_min': 34.600, 'lat_max': 34.700, 'lon_min': 126.750, 'lon_max': 126.850},
    '전남_고흥군': {'lat_min': 34.550, 'lat_max': 34.700, 'lon_min': 127.250, 'lon_max': 127.350},
    '전남_곡성군': {'lat_min': 35.250, 'lat_max': 35.350, 'lon_min': 127.250, 'lon_max': 127.350},
    '전남_구례군': {'lat_min': 35.150, 'lat_max': 35.250, 'lon_min': 127.400, 'lon_max': 127.550},
    '전남_담양군': {'lat_min': 35.300, 'lat_max': 35.400, 'lon_min': 126.950, 'lon_max': 127.050},
    '전남_보성군': {'lat_min': 34.750, 'lat_max': 34.850, 'lon_min': 127.050, 'lon_max': 127.150},
    '전남_신안군': {'lat_min': 34.750, 'lat_max': 34.900, 'lon_min': 126.050, 'lon_max': 126.200},
    '전남_영광군': {'lat_min': 35.250, 'lat_max': 35.350, 'lon_min': 126.450, 'lon_max': 126.600},
    '전남_영암군': {'lat_min': 34.750, 'lat_max': 34.850, 'lon_min': 126.650, 'lon_max': 126.750},
    '전남_완도군': {'lat_min': 34.250, 'lat_max': 34.400, 'lon_min': 126.700, 'lon_max': 126.850},
    '전남_장성군': {'lat_min': 35.250, 'lat_max': 35.350, 'lon_min': 126.750, 'lon_max': 126.850},
    '전남_장흥군': {'lat_min': 34.650, 'lat_max': 34.750, 'lon_min': 126.850, 'lon_max': 126.950},
    '전남_진도군': {'lat_min': 34.450, 'lat_max': 34.550, 'lon_min': 126.250, 'lon_max': 126.350},
    '전남_함평군': {'lat_min': 35.050, 'lat_max': 35.150, 'lon_min': 126.450, 'lon_max': 126.600},
    '전남_해남군': {'lat_min': 34.500, 'lat_max': 34.650, 'lon_min': 126.550, 'lon_max': 126.700},
    '전남_화순군': {'lat_min': 35.000, 'lat_max': 35.150, 'lon_min': 126.950, 'lon_max': 127.050},
    
    # 경북 (15개)
    '경북_고령군': {'lat_min': 35.700, 'lat_max': 35.800, 'lon_min': 128.200, 'lon_max': 128.350},
    '경북_문경시': {'lat_min': 36.550, 'lat_max': 36.650, 'lon_min': 128.150, 'lon_max': 128.250},
    '경북_봉화군': {'lat_min': 36.850, 'lat_max': 36.950, 'lon_min': 128.700, 'lon_max': 128.800},
    '경북_상주시': {'lat_min': 36.350, 'lat_max': 36.500, 'lon_min': 128.100, 'lon_max': 128.250},
    '경북_성주군': {'lat_min': 35.900, 'lat_max': 36.000, 'lon_min': 128.250, 'lon_max': 128.350},
    '경북_안동시': {'lat_min': 36.500, 'lat_max': 36.650, 'lon_min': 128.650, 'lon_max': 128.800},
    '경북_영덕군': {'lat_min': 36.350, 'lat_max': 36.500, 'lon_min': 129.300, 'lon_max': 129.450},
    '경북_영양군': {'lat_min': 36.600, 'lat_max': 36.750, 'lon_min': 129.050, 'lon_max': 129.200},
    '경북_영주시': {'lat_min': 36.750, 'lat_max': 36.900, 'lon_min': 128.550, 'lon_max': 128.700},
    '경북_영천시': {'lat_min': 35.950, 'lat_max': 36.050, 'lon_min': 128.900, 'lon_max': 129.000},
    '경북_울릉군': {'lat_min': 37.450, 'lat_max': 37.550, 'lon_min': 130.850, 'lon_max': 130.950},
    '경북_울진군': {'lat_min': 36.950, 'lat_max': 37.050, 'lon_min': 129.350, 'lon_max': 129.500},
    '경북_의성군': {'lat_min': 36.300, 'lat_max': 36.400, 'lon_min': 128.650, 'lon_max': 128.750},
    '경북_청도군': {'lat_min': 35.600, 'lat_max': 35.700, 'lon_min': 128.700, 'lon_max': 128.800},
    '경북_청송군': {'lat_min': 36.400, 'lat_max': 36.500, 'lon_min': 129.000, 'lon_max': 129.150},
    
    # 경남 (11개)
    '경남_거창군': {'lat_min': 35.550, 'lat_max': 35.800, 'lon_min': 127.850, 'lon_max': 128.150},
    '경남_고성군': {'lat_min': 34.900, 'lat_max': 35.100, 'lon_min': 128.200, 'lon_max': 128.450},
    '경남_남해군': {'lat_min': 34.750, 'lat_max': 34.950, 'lon_min': 127.800, 'lon_max': 128.000},
    '경남_밀양시': {'lat_min': 35.400, 'lat_max': 35.600, 'lon_min': 128.650, 'lon_max': 128.900},
    '경남_산청군': {'lat_min': 35.350, 'lat_max': 35.500, 'lon_min': 127.800, 'lon_max': 127.950},
    '경남_의령군': {'lat_min': 35.300, 'lat_max': 35.400, 'lon_min': 128.200, 'lon_max': 128.350},
    '경남_창녕군': {'lat_min': 35.500, 'lat_max': 35.600, 'lon_min': 128.450, 'lon_max': 128.550},
    '경남_하동군': {'lat_min': 35.000, 'lat_max': 35.150, 'lon_min': 127.700, 'lon_max': 127.850},
    '경남_함안군': {'lat_min': 35.250, 'lat_max': 35.350, 'lon_min': 128.350, 'lon_max': 128.450},
    '경남_함양군': {'lat_min': 35.500, 'lat_max': 35.600, 'lon_min': 127.650, 'lon_max': 127.800},
    '경남_합천군': {'lat_min': 35.550, 'lat_max': 35.650, 'lon_min': 128.100, 'lon_max': 128.250}
}

# 5. 지역별 데이터 추출
print(f"\n=== 84개 지역 고도 데이터 추출 ===")
extracted_data = []
total_extracted = 0

for region_name, bounds in target_regions.items():
    # 경위도 범위로 필터링
    region_mask = (
        (df['lat'] >= bounds['lat_min']) & 
        (df['lat'] <= bounds['lat_max']) & 
        (df['lon'] >= bounds['lon_min']) & 
        (df['lon'] <= bounds['lon_max'])
    )
    
    region_data = df[region_mask].copy()
    
    if len(region_data) > 0:
        # 0m 고도 제외 (바다 또는 NoData)
        valid_elevation = region_data[region_data['elevation'] > 0]
        
        if len(valid_elevation) > 0:
            stats = {
                '지역': region_name,
                '전체포인트수': len(region_data),
                '유효포인트수': len(valid_elevation),
                '최저고도': round(valid_elevation['elevation'].min(), 1),
                '최고고도': round(valid_elevation['elevation'].max(), 1),
                '평균고도': round(valid_elevation['elevation'].mean(), 1),
                '중간고도': round(valid_elevation['elevation'].median(), 1),
                '표준편차': round(valid_elevation['elevation'].std(), 1)
            }
            extracted_data.append(stats)
            total_extracted += len(valid_elevation)
            print(f"{region_name}: {len(valid_elevation):,}개 포인트, 평균 {stats['평균고도']}m")
        else:
            print(f"{region_name}: 유효한 고도 데이터 없음")
    else:
        print(f"{region_name}: 좌표 범위에 데이터 없음")

# 6. 결과 저장
if extracted_data:
    result_df = pd.DataFrame(extracted_data)
    
    # CSV 저장
    output_path = r'D:\Data\84개지역_고도통계.csv'
    result_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    print(f"\n=== 추출 완료 ===")
    print(f"추출된 지역 수: {len(result_df)}개 / 84개")
    print(f"총 유효 데이터: {total_extracted:,}개")
    print(f"저장 위치: {output_path}")
    
    # 결과 미리보기
    print(f"\n=== 결과 미리보기 ===")
    print(result_df.head(10))
    
    # 고도 통계
    print(f"\n=== 고도 통계 ===")
    highest = result_df.loc[result_df['평균고도'].idxmax()]
    lowest = result_df.loc[result_df['평균고도'].idxmin()]
    
    print(f"평균고도 최고: {highest['지역']} ({highest['평균고도']:.1f}m)")
    print(f"평균고도 최저: {lowest['지역']} ({lowest['평균고도']:.1f}m)")
    print(f"전체 평균고도: {result_df['평균고도'].mean():.1f}m")
    
    # 도별 통계
    print(f"\n=== 도별 평균고도 ===")
    result_df['도'] = result_df['지역'].str.split('_').str[0]
    province_stats = result_df.groupby('도')['평균고도'].agg(['mean', 'min', 'max']).round(1)
    province_stats.columns = ['평균', '최저', '최고']
    print(province_stats.sort_values('평균', ascending=False))
    
else:
    print("추출된 데이터가 없습니다.")