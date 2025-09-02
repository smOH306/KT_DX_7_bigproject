# -*- coding: utf-8 -*-
"""
DEM 이미지에서 고도 데이터를 CSV로 추출 (오류 수정 버전)
"""

import rasterio
import numpy as np
import pandas as pd
import os

# DEM 파일 경로
file_path = r'D:\Data\한반도90m_GRS80.img'
csv_path = r'D:\Data\한반도90m_고도데이터.csv'

# results 리스트를 먼저 초기화
results = []

print("DEM 파일을 읽는 중...")
try:
    with rasterio.open(file_path) as src:
        print(f"파일 크기: {src.width} x {src.height}")
        print(f"좌표계: {src.crs}")
        
        # 전체 데이터 읽기 (1번 밴드)
        elevation_data = src.read(1)
        
        # 유효한 고도값만 추출
        valid_mask = elevation_data != src.nodata
        valid_count = np.sum(valid_mask)
        print(f"유효한 픽셀 수: {valid_count:,}개")
        
        print("데이터 추출 중...")
        processed = 0
        
        # 수정된 좌표 변환 방법
        for i in range(elevation_data.shape[0]):
            for j in range(elevation_data.shape[1]):
                if valid_mask[i, j]:
                    # src.xy()를 개별적으로 호출
                    x, y = src.xy(i, j)  # row, col 순서로 전달
                    
                    results.append({
                        'lon': float(x),                    # 경도
                        'lat': float(y),                    # 위도  
                        'elevation': float(elevation_data[i, j])  # 고도
                    })
                    processed += 1
                    
                    # 진행 상황 표시 (50,000개마다)
                    if processed % 50000 == 0:
                        print(f"처리 완료: {processed:,}/{valid_count:,} ({processed/valid_count*100:.1f}%)")

    # DataFrame 생성 및 저장
    if results:
        print("DataFrame 생성 중...")
        df = pd.DataFrame(results)
        
        print("CSV 파일로 저장 중...")
        df.to_csv(
            csv_path, 
            index=False,
            encoding='utf-8-sig',
            float_format='%.6f'
        )
        
        print(f"\n=== 저장 완료 ===")
        print(f"파일 위치: {csv_path}")
        print(f"총 데이터: {len(results):,}개")
        
        # 통계 정보
        print(f"\n=== 고도 통계 ===")
        print(f"최소 고도: {df['elevation'].min():.1f}m")
        print(f"최대 고도: {df['elevation'].max():.1f}m")
        print(f"평균 고도: {df['elevation'].mean():.1f}m")
        
    else:
        print("유효한 데이터가 없습니다.")

except Exception as e:
    print(f"오류 발생: {e}")
    if results:
        print(f"현재까지 {len(results):,}개 포인트가 처리되었습니다.")

finally:
    print("작업 완료")
