#include <stdio.h>
#pragma warning(disable:4996)
int max(int x, int y);
int min(int x, int y);

void main() {
	int i, j;
	printf("정수 2개를 입력하시오 : ");
	scanf_s("%d %d", &i, &j);
	printf("max(%d,%d) = %d \n", i, j, max(i, j));
	printf("min(%d,%d) = %d \n", i, j, min(i, j));
}

int max(int x, int y) { // max() 함수 정의
	return(x > y ? x : y); // 최댓값 반환
}
int min(int x, int y) { // min() 함수 정의
	if (x > y)
		return y; // 최솟값 반환
	else
		return x; // 최댓값 반환


}
