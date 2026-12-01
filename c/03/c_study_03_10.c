#include <stdio.h>
int main() {
	// 증,감 연산자의 사용 예
	int x = 5, a, b;
	a = ++x * x--;
	b = x * 10;
	printf("a = %d, b = %d, x = %d\n", a, b, x);
} // 결과 a = 36, b = 50, x = 5
