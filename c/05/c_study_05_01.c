#include <stdio.h>
#include <math.h>

void main() {
	double x = 12.34;
	int i = -5, j = 2;
	int a, b, c;
	a = ceil(x); // ceil(x) : x 이상의 최소 정숫값
	b = floor(x); // floor(x) : x 미만의 최대 정숫값
	c = pow(4,j); // pow(x,y) : xy의 값
	printf("abs(-5) = %d \n", abs(i)); // abs: x의 절댓값
	printf("ceil(12.34) = %d \n", a);
}
