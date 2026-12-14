// 참고에 의한 자료 전달 방법 ( 주소 )
#include <stdio.h>
void swap(int *x, int *y); // swap 함수의 원형 선언
void main() {
	int a = 3, b = 5;
	printf("호출 전 a=%d, b=%d\n", a, b);  // swap() 함수 호출
	swap(&a, &b);
	printf("호출 후 a=%d, b=%d\n", a, b);
}
void swap(int *x, int *y) {
	int temp;
	temp = *x;
		*x = *y;
	*y = temp;
	printf("함수 내 x = %d, y = %d \n", x, y);
}

/*
호출 전 a=3, b=5
함수 내 x = -1406143116, y = -1406143084 => 주소
호출 후 a=5, b=3
*/
