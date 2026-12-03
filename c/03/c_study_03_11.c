#include <stdio.h>
int main() {
	// 관계 연산자
	int a = 4, b, c, d;
	b = a > 2;
	printf("b = %d\n", b);
	c = a < 2;
	printf("c = %d\n", c);
	d = a == 4;
	printf("d = %d\n", d);
}
/* 결과
 b = 1
c = 0
d = 1
참과 거짓은 1과0으로 표현됨
*/
